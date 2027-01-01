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

## Day 54: Evaluation Dataset Drift Gate (Python)

[`day-54-eval-dataset-drift-gate/`](day-54-eval-dataset-drift-gate/) - An AI evaluation score is only comparable between runs if the dataset still describes the same population; if prompt lengths, channel mix, label balance or missing-value patterns silently shift, a score change may mean the data moved rather than the model improving. This pure-stdlib gate compares a current dataset against the golden baseline before an eval run is trusted, and returns PASS, WARN or FAIL with the worst-offending features named first.

Research basis: Population Stability Index is the standard tabular drift metric, computed by bucketing a feature on reference quantiles and summing (actual - expected) * ln(actual / expected) across bins, with the widely used bands of below 0.10 stable, 0.10 to 0.25 moderate shift worth investigating, and 0.25 and above a major shift. Best practice is 10 to 20 quantile bins taken from the baseline so each bin holds roughly equal mass, with epsilon smoothing (around 1e-4) so an empty bin does not produce ln(0). PSI is an effect-size measure, which matters because the Kolmogorov-Smirnov test flags trivially small differences as significant at large sample sizes, so significance alone should not drive the decision. Chi-square tests cover categorical features, and monitoring should include label or output distribution and data-quality signals such as null rates, not features alone, since a jump in missing values is itself drift. Sources: https://www.hackingnote.com/en/machine-learning/psi/ and https://app.skillstechtalk.com/lessons/de-ml-05/read

Design: The gate is effect-size first, using PSI, total variation distance and missing-rate delta against configurable thresholds, with KS and chi-square p-values reported as supporting evidence rather than sole triggers. Bin edges are frozen from reference quantiles only, because re-binning on current data would hide the shift being measured, and tied quantile edges are merged so discrete and constant features behave sanely. Categorical features get PSI, total variation and a chi-square homogeneity test whose expected counts come from the pooled distribution, so categories that appear or vanish are caught instead of dropped. The label column is reported as its own kind because label-balance shift alone can invalidate an eval comparison. Input handling is explicit: schema mismatch, empty datasets, mismatched column lengths, entirely-missing features and inf values raise errors naming the feature, while None and NaN are counted as missing and measured. Features are sorted worst-first so the report names offenders instead of hiding them inside an average.

Tests: 29/29 unittest cases passing, including hand-checkable numbers (PSI of shares [0.5, 0.5] vs [0.25, 0.75] equals 0.25 * ln(3), KS D of [1, 2, 3] vs [1, 2, 4] equals 1/3, total variation of a half-shift equals 0.5), identical distributions passing with PSI near zero, shifted mean and label balance failing with the feature named, missing-rate shift, new-category detection, constant and tied-quantile features, and every validation error path. The demo prints a PASS scenario and a drifted FAIL scenario naming prompt_tokens, channel, label and user_tier as worst offenders.

```bash
cd day-54-eval-dataset-drift-gate
python3 -m unittest -v
python3 drift_gate.py
```

![Day 54 actual test output](docs/screenshots/day-54-output.svg)

## Contributors

- **Mashhood Ali** ([@MASHHOOD2019](https://github.com/MASHHOOD2019)) - author and maintainer.

## License

MIT. See [LICENSE](LICENSE).
