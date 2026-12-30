# QA Testing Engineering - Days 51 to 55

QA and AI evaluation engineering: contract tests, flake governance, statistical regression gates for LLM systems.

## Day 52: LLM Eval Regression Gate (Python)

[`day-52-eval-regression-gate/`](day-52-eval-regression-gate/) - a naive
CI gate ("candidate score must be at least the baseline score") fails
identical systems about half the time, because an eval pass rate is an
estimate: at p=0.85 over 200 cases the standard error alone is roughly
2.5 points. Teams then learn to ignore the gate, which is worse than
having none.

Research basis: trustworthy eval gates compare baseline and candidate on
the same cases (paired), report confidence intervals instead of a bare
win rate, use McNemar's test on discordant pairs, slice results so a
headline improvement cannot hide a broken behaviour, and treat
policy/critical cases as non-negotiable. Sources:
https://three-doctors.com/?page_id=10032 and
https://www.aicassindra.com/blogs/llm/llm_evaluation_harness_regression_testing.html

Design: three verdicts kept separate - PASS (non-inferiority proven
within a configured margin), FAIL (significant regression, a slice
regression beyond its margin, or any critical case failing), and
INSUFFICIENT_DATA (the run cannot prove either way; collect more
cases). Exact McNemar p-value on fixed-vs-broken pairs, paired bootstrap
confidence interval with a fixed seed so CI verdicts are reproducible,
per-slice reports with a minimum slice size below which a slice is
reported but not judged, and exact fixed/broken case lists for triage.

Tests: 15/15 unittest cases pass, including a slice regression hidden
by an improving headline and a critical failure inside an overall win.

```bash
cd day-52-eval-regression-gate
python3 -m unittest -v
```

![Day 52 actual test output](docs/screenshots/day-52-output.svg)

## Contributors

- **Mashhood Ali** ([@MASHHOOD2019](https://github.com/MASHHOOD2019)) - author and maintainer.

## License

MIT. See [LICENSE](LICENSE).
