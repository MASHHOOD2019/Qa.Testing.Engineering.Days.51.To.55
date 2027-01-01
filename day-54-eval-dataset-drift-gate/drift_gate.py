"""Evaluation dataset drift gate for AI evaluation / QA work.

Before trusting an evaluation run, check that the golden (baseline)
dataset and the current dataset still describe the same population.
If the inputs, label balance or missing-value pattern have silently
shifted, a score change may mean "the data moved", not "the model got
better or worse", and comparing the two runs is meaningless.

Pure standard library. Column-oriented input: dict[str, list].

Metrics, per feature:
  numeric      Population Stability Index (PSI) on reference-quantile
               bins with epsilon smoothing, plus the two-sample
               Kolmogorov-Smirnov D statistic with an asymptotic
               p-value approximation.
  categorical  PSI on category shares, total variation distance, and a
               chi-square homogeneity statistic with p-value.
  label        treated as categorical and reported separately, because
               label-balance shift alone can invalidate an eval.
  all          missing-value rate shift (None and NaN count as missing).

Gate decision is effect-size first: PSI / total variation / missing
delta against configurable thresholds. P-values are reported and used
only as a supporting signal for KS, because with very large samples a
trivially small shift is "significant" while mattering not at all.

Decision: FAIL if any feature fails, WARN if any feature warns, else
PASS. Features are reported worst-first so the offender is named, not
buried in an average.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "Thresholds",
    "FeatureReport",
    "GateReport",
    "psi_from_shares",
    "psi_numeric",
    "ks_two_sample",
    "total_variation",
    "chi_square_categorical",
    "rows_to_columns",
    "evaluate_drift",
]

_EPSILON = 1e-4


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Thresholds:
    """Gate thresholds. Defaults follow the widely used PSI bands:
    below 0.10 stable, 0.10 to 0.25 investigate, 0.25 and above major
    shift. Total variation uses the same scale so one mental model
    covers numeric and categorical features."""

    psi_warn: float = 0.10
    psi_fail: float = 0.25
    tv_warn: float = 0.10
    tv_fail: float = 0.25
    ks_warn_d: float = 0.10
    ks_fail_d: float = 0.25
    ks_alpha: float = 0.05
    missing_warn: float = 0.05
    missing_fail: float = 0.15
    bins: int = 10
    epsilon: float = _EPSILON

    def __post_init__(self) -> None:
        for name in ("psi", "tv", "ks", "missing"):
            warn = getattr(self, f"{name}_warn") if name != "ks" else self.ks_warn_d
            fail = getattr(self, f"{name}_fail") if name != "ks" else self.ks_fail_d
            if not (0.0 <= warn < fail):
                raise ValueError(
                    f"{name} thresholds must satisfy 0 <= warn < fail, "
                    f"got warn={warn}, fail={fail}"
                )
        if not 0.0 < self.ks_alpha < 1.0:
            raise ValueError(f"ks_alpha must be in (0, 1), got {self.ks_alpha}")
        if self.bins < 2:
            raise ValueError(f"bins must be >= 2, got {self.bins}")
        if not 0.0 < self.epsilon < 0.01:
            raise ValueError(f"epsilon must be in (0, 0.01), got {self.epsilon}")


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

@dataclass
class FeatureReport:
    name: str
    kind: str  # "numeric", "categorical" or "label"
    status: str  # "PASS", "WARN" or "FAIL"
    psi: float
    missing_ref: float
    missing_cur: float
    ks_d: float | None = None
    ks_p: float | None = None
    tv: float | None = None
    chi2: float | None = None
    chi2_p: float | None = None
    reasons: tuple[str, ...] = ()

    @property
    def missing_delta(self) -> float:
        return abs(self.missing_cur - self.missing_ref)

    @property
    def severity(self) -> float:
        """Sort key: status first, then the largest effect size."""
        base = {"FAIL": 2.0, "WARN": 1.0, "PASS": 0.0}[self.status]
        return base + max(self.psi, self.tv or 0.0, self.missing_delta)

    def line(self) -> str:
        parts = [f"{self.status:<4} {self.name} ({self.kind})",
                 f"PSI={self.psi:.4f}"]
        if self.ks_d is not None:
            parts.append(f"KS D={self.ks_d:.4f} p={self.ks_p:.4g}")
        if self.tv is not None:
            parts.append(f"TV={self.tv:.4f}")
        if self.chi2 is not None:
            parts.append(f"chi2={self.chi2:.2f} p={self.chi2_p:.4g}")
        parts.append(
            f"missing {self.missing_ref:.1%} -> {self.missing_cur:.1%}"
        )
        text = "  ".join(parts)
        if self.reasons:
            text += "  [" + "; ".join(self.reasons) + "]"
        return text


@dataclass
class GateReport:
    decision: str  # "PASS", "WARN" or "FAIL"
    features: list[FeatureReport] = field(default_factory=list)
    n_ref: int = 0
    n_cur: int = 0

    @property
    def worst_offenders(self) -> list[FeatureReport]:
        return [f for f in self.features if f.status != "PASS"]

    def summary(self) -> str:
        lines = [
            f"Drift gate: {self.decision} "
            f"(reference rows={self.n_ref}, current rows={self.n_cur}, "
            f"features={len(self.features)})"
        ]
        lines.extend("  " + f.line() for f in self.features)
        if self.worst_offenders:
            names = ", ".join(f.name for f in self.worst_offenders)
            lines.append(f"Worst offenders: {names}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "n_ref": self.n_ref,
            "n_cur": self.n_cur,
            "features": [
                {
                    "name": f.name, "kind": f.kind, "status": f.status,
                    "psi": f.psi, "ks_d": f.ks_d, "ks_p": f.ks_p,
                    "tv": f.tv, "chi2": f.chi2, "chi2_p": f.chi2_p,
                    "missing_ref": f.missing_ref,
                    "missing_cur": f.missing_cur,
                    "reasons": list(f.reasons),
                }
                for f in self.features
            ],
        }


# --------------------------------------------------------------------------
# Core statistics
# --------------------------------------------------------------------------

def psi_from_shares(expected: list[float], actual: list[float],
                    epsilon: float = _EPSILON) -> float:
    """PSI from aligned bin shares: sum((a - e) * ln(a / e)).

    Shares are floored at epsilon so an empty bin contributes a large
    but finite penalty instead of crashing on ln(0). Hand-checkable:
    shares [0.5, 0.5] vs [0.25, 0.75] give 0.25 * ln(3) = 0.27465...
    """
    if len(expected) != len(actual) or not expected:
        raise ValueError("expected and actual shares must be non-empty and aligned")
    total = 0.0
    for e, a in zip(expected, actual):
        e = max(e, epsilon)
        a = max(a, epsilon)
        total += (a - e) * math.log(a / e)
    return total


def _quantile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[int(pos)]
    return sorted_values[lo] * (hi - pos) + sorted_values[hi] * (pos - lo)


def psi_numeric(reference: list[float], current: list[float],
                bins: int = 10, epsilon: float = _EPSILON) -> float:
    """PSI with bins frozen from reference quantiles.

    Freezing the edges on the reference is the whole point: re-binning
    on the current data would hide the shift being measured. Tied
    quantile edges (discrete or constant features) are merged; a
    constant reference scores 0.0 if current is the same constant and
    a large fixed penalty otherwise.
    """
    if not reference or not current:
        raise ValueError("psi_numeric needs non-empty samples")
    ref_sorted = sorted(reference)
    if ref_sorted[0] == ref_sorted[-1]:
        return 0.0 if all(v == ref_sorted[0] for v in current) else 1.0
    edges: list[float] = []
    for i in range(1, bins):
        edge = _quantile(ref_sorted, i / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)

    def shares(values: list[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in values:
            idx = 0
            while idx < len(edges) and v > edges[idx]:
                idx += 1
            counts[idx] += 1
        return [c / len(values) for c in counts]

    return psi_from_shares(shares(reference), shares(current), epsilon)


def ks_two_sample(reference: list[float],
                  current: list[float]) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov D and asymptotic p-value.

    D is the largest gap between the empirical CDFs. The p-value uses
    the standard Kolmogorov distribution series with the usual
    finite-sample lambda correction; it is an approximation, which is
    why the gate treats D (effect size) as primary.
    """
    if not reference or not current:
        raise ValueError("ks_two_sample needs non-empty samples")
    ref = sorted(reference)
    cur = sorted(current)
    n, m = len(ref), len(cur)
    i = j = 0
    d = 0.0
    # Walk distinct values in order, advancing BOTH samples past each
    # value before comparing CDFs. Advancing only one side on a tie
    # would invent a gap that does not exist (identical samples must
    # give D = 0).
    while i < n or j < m:
        candidates = []
        if i < n:
            candidates.append(ref[i])
        if j < m:
            candidates.append(cur[j])
        value = min(candidates)
        while i < n and ref[i] == value:
            i += 1
        while j < m and cur[j] == value:
            j += 1
        d = max(d, abs(i / n - j / m))
    if d == 0.0:
        return 0.0, 1.0
    n_eff = (n * m) / (n + m)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d
    p = 0.0
    for k in range(1, 101):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        p += term
        if abs(term) < 1e-12:
            break
    return d, min(1.0, max(0.0, p))


def _category_shares(reference: list, current: list):
    cats = sorted({*reference, *current}, key=repr)
    ref_counts = {c: 0 for c in cats}
    cur_counts = {c: 0 for c in cats}
    for v in reference:
        ref_counts[v] += 1
    for v in current:
        cur_counts[v] += 1
    ref_shares = [ref_counts[c] / len(reference) for c in cats]
    cur_shares = [cur_counts[c] / len(current) for c in cats]
    return cats, ref_shares, cur_shares, ref_counts, cur_counts


def total_variation(reference: list, current: list) -> float:
    """Total variation distance between category distributions, in
    [0, 1]: 0 identical, 1 completely disjoint support."""
    if not reference or not current:
        raise ValueError("total_variation needs non-empty samples")
    _, ref_shares, cur_shares, _, _ = _category_shares(reference, current)
    return 0.5 * sum(abs(a - e) for e, a in zip(ref_shares, cur_shares))


def _gammaincc(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x), Numerical Recipes
    series / continued-fraction split. Used for the chi-square p-value."""
    if x < 0 or a <= 0:
        raise ValueError("gammaincc needs x >= 0 and a > 0")
    if x == 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        # Series for P(a, x), return 1 - P.
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(-x + a * math.log(x) - gln)
    # Continued fraction for Q(a, x) directly.
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi_square_categorical(reference: list,
                           current: list) -> tuple[float, int, float]:
    """Chi-square homogeneity statistic, degrees of freedom, p-value.

    Expected counts come from the pooled distribution. A category that
    appears in only one sample still contributes (its pooled expected
    count is positive), so new or vanished categories are caught.
    """
    if not reference or not current:
        raise ValueError("chi_square_categorical needs non-empty samples")
    cats, _, _, ref_counts, cur_counts = _category_shares(reference, current)
    n_ref, n_cur = len(reference), len(current)
    total = n_ref + n_cur
    stat = 0.0
    for c in cats:
        pooled = (ref_counts[c] + cur_counts[c]) / total
        for observed, n in ((ref_counts[c], n_ref), (cur_counts[c], n_cur)):
            expected = pooled * n
            if expected > 0:
                stat += (observed - expected) ** 2 / expected
    dof = max(1, len(cats) - 1)
    p = _gammaincc(dof / 2.0, stat / 2.0) if stat > 0 else 1.0
    return stat, dof, min(1.0, max(0.0, p))


# --------------------------------------------------------------------------
# Dataset handling
# --------------------------------------------------------------------------

def rows_to_columns(rows: list[dict]) -> dict[str, list]:
    """Convert list-of-dict rows to the column form evaluate_drift takes.
    Missing keys become None (counted as missing, not dropped)."""
    if not rows:
        raise ValueError("rows_to_columns needs at least one row")
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    return {k: [row.get(k) for row in rows] for k in keys}


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _validate_dataset(data: dict[str, list], label: str) -> int:
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{label} dataset must be a non-empty dict of columns")
    lengths = {len(v) for v in data.values()}
    if len(lengths) != 1:
        raise ValueError(f"{label} dataset columns have mismatched lengths")
    n = lengths.pop()
    if n == 0:
        raise ValueError(f"{label} dataset has zero rows")
    return n


def _split_missing(values: list) -> tuple[list, float]:
    present = [v for v in values if not _is_missing(v)]
    return present, 1.0 - len(present) / len(values)


def _is_numeric(values: list) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in values)


def evaluate_drift(reference: dict[str, list], current: dict[str, list],
                   numeric_features: list[str] | None = None,
                   categorical_features: list[str] | None = None,
                   label_feature: str | None = None,
                   thresholds: Thresholds | None = None) -> GateReport:
    """Compare current against the reference (golden) dataset.

    Feature kinds are auto-detected (all-numeric columns are numeric,
    anything else categorical) unless pinned by the caller. Schema
    must match exactly: a silently dropped or renamed column is drift
    of the worst kind, so it raises instead of being skipped.
    Non-finite values (inf / -inf) raise ValueError naming the feature;
    None and NaN are treated as missing and measured, not hidden.
    """
    t = thresholds or Thresholds()
    n_ref = _validate_dataset(reference, "reference")
    n_cur = _validate_dataset(current, "current")

    ref_keys, cur_keys = set(reference), set(current)
    if ref_keys != cur_keys:
        raise ValueError(
            f"schema mismatch: missing in current={sorted(ref_keys - cur_keys)}, "
            f"extra in current={sorted(cur_keys - ref_keys)}"
        )
    pinned = set(numeric_features or []) | set(categorical_features or [])
    unknown = pinned - ref_keys
    if unknown:
        raise ValueError(f"pinned features not in dataset: {sorted(unknown)}")
    if label_feature is not None and label_feature not in ref_keys:
        raise ValueError(f"label_feature not in dataset: {label_feature}")

    reports: list[FeatureReport] = []
    for name in reference:
        ref_present, miss_ref = _split_missing(reference[name])
        cur_present, miss_cur = _split_missing(current[name])
        if not ref_present or not cur_present:
            raise ValueError(
                f"feature '{name}' is entirely missing in "
                f"{'reference' if not ref_present else 'current'} data"
            )
        for v in ref_present + cur_present:
            if isinstance(v, float) and math.isinf(v):
                raise ValueError(
                    f"feature '{name}' contains a non-finite value (inf); "
                    "fix or remove it before gating"
                )

        if name == label_feature:
            kind = "label"
        elif numeric_features and name in numeric_features:
            kind = "numeric"
        elif categorical_features and name in categorical_features:
            kind = "categorical"
        else:
            kind = "numeric" if _is_numeric(ref_present + cur_present) \
                else "categorical"

        reasons: list[str] = []
        status = "PASS"

        def escalate(level: str, reason: str) -> None:
            nonlocal status
            reasons.append(reason)
            if level == "FAIL" or status == "PASS":
                status = level

        missing_delta = abs(miss_cur - miss_ref)
        if missing_delta >= t.missing_fail:
            escalate("FAIL", f"missing rate moved {missing_delta:.1%}")
        elif missing_delta >= t.missing_warn:
            escalate("WARN", f"missing rate moved {missing_delta:.1%}")

        ks_d = ks_p = tv = chi2 = chi2_p = None
        if kind == "numeric":
            ref_num = [float(v) for v in ref_present]
            cur_num = [float(v) for v in cur_present]
            psi = psi_numeric(ref_num, cur_num, t.bins, t.epsilon)
            ks_d, ks_p = ks_two_sample(ref_num, cur_num)
            if ks_p < t.ks_alpha and ks_d >= t.ks_fail_d:
                escalate("FAIL", f"KS D={ks_d:.3f} p={ks_p:.3g}")
            elif ks_p < t.ks_alpha and ks_d >= t.ks_warn_d:
                escalate("WARN", f"KS D={ks_d:.3f} p={ks_p:.3g}")
        else:
            _, ref_shares, cur_shares, _, _ = _category_shares(
                ref_present, cur_present)
            psi = psi_from_shares(ref_shares, cur_shares, t.epsilon)
            tv = total_variation(ref_present, cur_present)
            chi2, _, chi2_p = chi_square_categorical(ref_present, cur_present)
            if tv >= t.tv_fail:
                escalate("FAIL", f"total variation {tv:.3f}")
            elif tv >= t.tv_warn:
                escalate("WARN", f"total variation {tv:.3f}")

        if psi >= t.psi_fail:
            escalate("FAIL", f"PSI {psi:.3f} >= {t.psi_fail}")
        elif psi >= t.psi_warn:
            escalate("WARN", f"PSI {psi:.3f} >= {t.psi_warn}")

        reports.append(FeatureReport(
            name=name, kind=kind, status=status, psi=psi,
            missing_ref=miss_ref, missing_cur=miss_cur,
            ks_d=ks_d, ks_p=ks_p, tv=tv, chi2=chi2, chi2_p=chi2_p,
            reasons=tuple(reasons),
        ))

    reports.sort(key=lambda f: f.severity, reverse=True)
    if any(f.status == "FAIL" for f in reports):
        decision = "FAIL"
    elif any(f.status == "WARN" for f in reports):
        decision = "WARN"
    else:
        decision = "PASS"
    return GateReport(decision=decision, features=reports,
                      n_ref=n_ref, n_cur=n_cur)


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

def _demo() -> None:
    rng = random.Random(42)
    n = 2000

    def make(prompt_len_mean: float, label_yes: float,
             channel_weights: list[float], missing_rate: float) -> dict:
        channels = ["web", "api", "mobile"]
        return {
            "prompt_tokens": [rng.gauss(prompt_len_mean, 40) for _ in range(n)],
            "latency_ms": [rng.gauss(320, 60) for _ in range(n)],
            "channel": rng.choices(channels, weights=channel_weights, k=n),
            "label": ["yes" if rng.random() < label_yes else "no"
                      for _ in range(n)],
            "user_tier": [None if rng.random() < missing_rate
                          else rng.choice(["free", "pro"]) for _ in range(n)],
        }

    baseline = make(220, 0.50, [0.5, 0.3, 0.2], 0.01)
    # Same generator settings: the gate should pass its own baseline.
    same = make(220, 0.50, [0.5, 0.3, 0.2], 0.01)
    print("Scenario 1: fresh sample, same distribution")
    print(evaluate_drift(baseline, same, label_feature="label").summary())
    print()
    # Prompt lengths ballooned, labels flipped toward yes, mobile share
    # jumped and tier went missing: exactly the silent drift that makes
    # an eval score comparison meaningless.
    drifted = make(340, 0.78, [0.2, 0.3, 0.5], 0.22)
    print("Scenario 2: silently drifted dataset")
    print(evaluate_drift(baseline, drifted, label_feature="label").summary())


if __name__ == "__main__":
    _demo()
