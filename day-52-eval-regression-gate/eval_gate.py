"""Statistical regression gate for LLM evaluation runs.

A naive gate ("candidate score must be >= baseline score") fails
identical systems about half the time, because an eval pass rate is an
estimate with sampling noise: at p=0.85 over 200 cases the standard
error alone is about 2.5 points. This gate compares baseline and
candidate on the SAME cases (paired), and separates three outcomes
that teams usually blur together:

  PASS              non-inferiority proven within the margin
  FAIL              a real regression, or a critical case broke
  INSUFFICIENT_DATA the run cannot prove either way; collect more cases

Method: exact McNemar test on discordant pairs (fixed vs broken),
paired bootstrap confidence interval for the pass-rate delta
(deterministic seed, so CI verdicts are reproducible), per-slice
regression checks so a headline improvement cannot hide a broken
behaviour slice, and a hard rule that critical/policy cases must pass.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum


class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    slice: str
    baseline_pass: bool
    candidate_pass: bool
    critical: bool = False


@dataclass(frozen=True)
class GateConfig:
    min_cases: int = 100
    min_slice_cases: int = 20
    # Non-inferiority margin: candidate may be at most this much worse
    # (pass-rate fraction) before it counts as a regression.
    margin: float = 0.02
    slice_margin: float = 0.10
    alpha: float = 0.05
    bootstrap_iterations: int = 4000
    seed: int = 20261230

    def __post_init__(self) -> None:
        if self.min_cases < 1 or self.min_slice_cases < 1:
            raise ValueError("minimum case counts must be positive")
        if not 0 <= self.margin < 1 or not 0 <= self.slice_margin < 1:
            raise ValueError("margins must be in [0, 1)")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.bootstrap_iterations < 200:
            raise ValueError("bootstrap_iterations too small to trust")


@dataclass
class SliceReport:
    slice: str
    cases: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    judged: bool  # False when below min_slice_cases


@dataclass
class GateReport:
    verdict: Verdict
    cases: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    ci_low: float
    ci_high: float
    fixed: list[str]
    broken: list[str]
    mcnemar_p: float
    slices: list[SliceReport]
    reasons: list[str] = field(default_factory=list)


def mcnemar_exact_p(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on discordants)."""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(deltas: list[int], cfg: GateConfig) -> tuple[float, float]:
    """Percentile CI for the mean paired delta, resampling cases."""
    rng = random.Random(cfg.seed)
    n = len(deltas)
    means = []
    for _ in range(cfg.bootstrap_iterations):
        total = sum(deltas[rng.randrange(n)] for _ in range(n))
        means.append(total / n)
    means.sort()
    lo = means[int((cfg.alpha / 2) * len(means))]
    hi = means[min(len(means) - 1, int((1 - cfg.alpha / 2) * len(means)))]
    return lo, hi


def evaluate(cases: list[CaseResult], cfg: GateConfig = GateConfig()) -> GateReport:
    if not cases:
        raise ValueError("no cases supplied")
    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case_id in results")
    for c in cases:
        if not c.case_id or not c.slice:
            raise ValueError("case_id and slice must be non-empty")

    n = len(cases)
    baseline_rate = sum(c.baseline_pass for c in cases) / n
    candidate_rate = sum(c.candidate_pass for c in cases) / n
    deltas = [int(c.candidate_pass) - int(c.baseline_pass) for c in cases]
    fixed = sorted(c.case_id for c in cases if not c.baseline_pass and c.candidate_pass)
    broken = sorted(c.case_id for c in cases if c.baseline_pass and not c.candidate_pass)
    p = mcnemar_exact_p(len(fixed), len(broken))
    ci_low, ci_high = paired_bootstrap_ci(deltas, cfg)

    slice_names = sorted({c.slice for c in cases})
    slices: list[SliceReport] = []
    for name in slice_names:
        sub = [c for c in cases if c.slice == name]
        b = sum(c.baseline_pass for c in sub) / len(sub)
        cand = sum(c.candidate_pass for c in sub) / len(sub)
        slices.append(SliceReport(name, len(sub), b, cand, cand - b,
                                  len(sub) >= cfg.min_slice_cases))

    reasons: list[str] = []
    verdict = Verdict.PASS

    critical_broken = sorted(c.case_id for c in cases
                             if c.critical and not c.candidate_pass)
    if critical_broken:
        verdict = Verdict.FAIL
        reasons.append(f"critical cases failing in candidate: {critical_broken}")

    for s in slices:
        if s.judged and s.delta < -cfg.slice_margin:
            verdict = Verdict.FAIL
            reasons.append(
                f"slice '{s.slice}' regressed {s.delta:+.1%} "
                f"({s.cases} cases), beyond slice margin {cfg.slice_margin:.0%}")
        elif not s.judged:
            reasons.append(
                f"slice '{s.slice}' has {s.cases} cases "
                f"(< {cfg.min_slice_cases}); not judged")

    delta = candidate_rate - baseline_rate
    if verdict is not Verdict.FAIL:
        if n < cfg.min_cases:
            verdict = Verdict.INSUFFICIENT_DATA
            reasons.append(f"only {n} cases (< {cfg.min_cases} minimum)")
        elif ci_low >= -cfg.margin:
            reasons.append(
                f"non-inferiority proven: CI lower bound {ci_low:+.2%} "
                f"within margin {-cfg.margin:+.2%}")
        elif delta < 0 and p < cfg.alpha:
            verdict = Verdict.FAIL
            reasons.append(
                f"significant regression: delta {delta:+.2%}, "
                f"McNemar p={p:.4f}, fixed={len(fixed)} broken={len(broken)}")
        else:
            verdict = Verdict.INSUFFICIENT_DATA
            reasons.append(
                f"cannot prove non-inferiority: CI [{ci_low:+.2%}, {ci_high:+.2%}] "
                f"crosses margin {-cfg.margin:+.2%} without a significant "
                f"regression (p={p:.4f}); run more cases")

    return GateReport(verdict, n, baseline_rate, candidate_rate, delta,
                      ci_low, ci_high, fixed, broken, p, slices, reasons)


def format_report(r: GateReport) -> str:
    lines = [
        f"verdict: {r.verdict.value}  cases: {r.cases}",
        f"baseline: {r.baseline_rate:.2%}  candidate: {r.candidate_rate:.2%}  "
        f"delta: {r.delta:+.2%}  95% CI [{r.ci_low:+.2%}, {r.ci_high:+.2%}]",
        f"fixed: {len(r.fixed)}  broken: {len(r.broken)}  McNemar p: {r.mcnemar_p:.4f}",
    ]
    for s in r.slices:
        mark = "" if s.judged else " (not judged)"
        lines.append(f"  slice {s.slice}: {s.baseline_rate:.1%} -> "
                     f"{s.candidate_rate:.1%} ({s.delta:+.1%}, {s.cases} cases){mark}")
    lines += [f"reason: {reason}" for reason in r.reasons]
    return "\n".join(lines)
