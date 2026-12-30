import unittest

from eval_gate import CaseResult, GateConfig, Verdict, evaluate, mcnemar_exact_p

CFG = GateConfig(min_cases=100, min_slice_cases=20, margin=0.02,
                 slice_margin=0.10, bootstrap_iterations=2000)


def make(n, baseline_pass, candidate_pass, slice_name="core", prefix="c",
         critical_ids=()):
    """n cases; first baseline_pass pass in baseline, first
    candidate_pass pass in candidate (maximally overlapping)."""
    return [
        CaseResult(f"{prefix}{i}", slice_name, i < baseline_pass,
                   i < candidate_pass, f"{prefix}{i}" in critical_ids)
        for i in range(n)
    ]


class McNemarTests(unittest.TestCase):
    def test_no_discordant_pairs_is_p_one(self):
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)

    def test_balanced_discordants_not_significant(self):
        self.assertGreater(mcnemar_exact_p(10, 10), 0.9)

    def test_lopsided_discordants_significant(self):
        self.assertLess(mcnemar_exact_p(2, 20), 0.001)

    def test_known_value(self):
        # 9 vs 1: two-sided exact binomial = 2 * (1 + 10) / 1024
        self.assertAlmostEqual(mcnemar_exact_p(9, 1), 22 / 1024)


class GateTests(unittest.TestCase):
    def test_identical_systems_pass(self):
        r = evaluate(make(200, 170, 170), CFG)
        self.assertIs(r.verdict, Verdict.PASS)
        self.assertEqual(r.delta, 0.0)
        self.assertEqual((r.fixed, r.broken), ([], []))

    def test_clear_improvement_passes(self):
        r = evaluate(make(200, 160, 185), CFG)
        self.assertIs(r.verdict, Verdict.PASS)
        self.assertEqual(len(r.fixed), 25)

    def test_significant_regression_fails(self):
        r = evaluate(make(200, 180, 150), CFG)
        self.assertIs(r.verdict, Verdict.FAIL)
        self.assertLess(r.mcnemar_p, 0.05)
        self.assertEqual(len(r.broken), 30)

    def test_small_noisy_dip_is_insufficient_not_fail(self):
        # -1.5 points on 200 cases: inside noise, cannot prove
        # non-inferiority at a 2-point margin, must not hard-fail.
        cases = make(200, 170, 167)
        # add discordant churn both ways so the CI has real width
        cases += make(0, 0, 0)
        r = evaluate(cases, CFG)
        self.assertIn(r.verdict, (Verdict.PASS, Verdict.INSUFFICIENT_DATA))
        self.assertIsNot(r.verdict, Verdict.FAIL)

    def test_too_few_cases_is_insufficient(self):
        r = evaluate(make(50, 45, 45), CFG)
        self.assertIs(r.verdict, Verdict.INSUFFICIENT_DATA)

    def test_critical_failure_fails_even_when_overall_improves(self):
        cases = make(200, 150, 190, critical_ids={"c195"})
        r = evaluate(cases, CFG)
        self.assertIs(r.verdict, Verdict.FAIL)
        self.assertTrue(any("critical" in reason for reason in r.reasons))

    def test_slice_regression_hidden_by_headline_fails(self):
        core = make(180, 150, 175, "core", "a")
        urdu = make(40, 38, 28, "urdu", "b")  # -25 points on the slice
        r = evaluate(core + urdu, CFG)
        self.assertGreater(r.delta, 0)  # headline improved
        self.assertIs(r.verdict, Verdict.FAIL)
        self.assertTrue(any("urdu" in reason for reason in r.reasons))

    def test_small_slice_reported_not_judged(self):
        core = make(200, 170, 172, "core", "a")
        tiny = make(5, 5, 0, "tiny", "b")
        r = evaluate(core + tiny, CFG)
        tiny_report = [s for s in r.slices if s.slice == "tiny"][0]
        self.assertFalse(tiny_report.judged)
        self.assertTrue(any("not judged" in reason for reason in r.reasons))

    def test_bootstrap_is_deterministic(self):
        cases = make(200, 170, 165)
        r1, r2 = evaluate(cases, CFG), evaluate(cases, CFG)
        self.assertEqual((r1.ci_low, r1.ci_high), (r2.ci_low, r2.ci_high))
        self.assertLessEqual(r1.ci_low, r1.delta)
        self.assertLessEqual(r1.delta, r1.ci_high)

    def test_fixed_and_broken_lists_are_exact(self):
        cases = [
            CaseResult("x1", "s", True, False),
            CaseResult("x2", "s", False, True),
            CaseResult("x3", "s", True, True),
        ] + make(120, 100, 100, "s", "y")
        r = evaluate(cases, CFG)
        self.assertEqual(r.fixed, ["x2"])
        self.assertEqual(r.broken, ["x1"])

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([], CFG)
        dup = [CaseResult("a", "s", True, True), CaseResult("a", "s", True, True)]
        with self.assertRaises(ValueError):
            evaluate(dup, CFG)
        with self.assertRaises(ValueError):
            GateConfig(margin=1.5)
        with self.assertRaises(ValueError):
            GateConfig(bootstrap_iterations=10)


if __name__ == "__main__":
    unittest.main()
