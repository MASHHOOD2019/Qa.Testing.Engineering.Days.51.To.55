"""Tests for drift_gate. Expected values are hand-checkable where a
closed form exists (PSI shares, TV, KS D on tiny samples)."""

import math
import random
import unittest

from drift_gate import (
    Thresholds,
    chi_square_categorical,
    evaluate_drift,
    ks_two_sample,
    psi_from_shares,
    psi_numeric,
    rows_to_columns,
    total_variation,
)


class TestPsi(unittest.TestCase):
    def test_psi_identical_shares_is_zero(self):
        self.assertAlmostEqual(psi_from_shares([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_psi_hand_computed(self):
        # (0.25-0.5)*ln(0.5) + (0.75-0.5)*ln(1.5) = 0.25*ln(3)
        self.assertAlmostEqual(
            psi_from_shares([0.5, 0.5], [0.25, 0.75]),
            0.25 * math.log(3), places=10)

    def test_psi_empty_bin_is_finite_not_crash(self):
        value = psi_from_shares([0.5, 0.5], [1.0, 0.0])
        self.assertTrue(math.isfinite(value))
        self.assertGreater(value, 0.25)

    def test_psi_numeric_identical_near_zero(self):
        rng = random.Random(7)
        data = [rng.gauss(100, 15) for _ in range(5000)]
        self.assertAlmostEqual(psi_numeric(data, list(data)), 0.0, places=9)

    def test_psi_numeric_shifted_mean_is_large(self):
        rng = random.Random(7)
        ref = [rng.gauss(100, 15) for _ in range(5000)]
        cur = [rng.gauss(160, 15) for _ in range(5000)]
        self.assertGreater(psi_numeric(ref, cur), 0.25)

    def test_psi_numeric_constant_reference(self):
        self.assertEqual(psi_numeric([5.0] * 100, [5.0] * 100), 0.0)
        self.assertGreater(psi_numeric([5.0] * 100, [6.0] * 100), 0.25)

    def test_psi_numeric_tied_quantiles_do_not_crash(self):
        ref = [1.0] * 900 + [2.0] * 100
        cur = [1.0] * 500 + [2.0] * 500
        self.assertTrue(math.isfinite(psi_numeric(ref, cur)))


class TestKs(unittest.TestCase):
    def test_ks_identical(self):
        d, p = ks_two_sample([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(d, 0.0)
        self.assertEqual(p, 1.0)

    def test_ks_hand_computed_d(self):
        # CDFs differ by exactly 1/3 between x=3 and x=4.
        d, _ = ks_two_sample([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertAlmostEqual(d, 1.0 / 3.0)

    def test_ks_disjoint_samples(self):
        d, p = ks_two_sample([float(i) for i in range(100)],
                             [float(i) for i in range(1000, 1100)])
        self.assertEqual(d, 1.0)
        self.assertLess(p, 0.001)


class TestCategorical(unittest.TestCase):
    def test_tv_identical_and_disjoint(self):
        self.assertEqual(total_variation(["a", "b"], ["a", "b"]), 0.0)
        self.assertEqual(total_variation(["a", "a"], ["b", "b"]), 1.0)

    def test_tv_hand_computed(self):
        # shares [0.5, 0.5] -> [1.0, 0.0]: TV = 0.5*(0.5+0.5) = 0.5
        self.assertAlmostEqual(
            total_variation(["a", "b"], ["a", "a"]), 0.5)

    def test_chi2_identical_is_zero(self):
        stat, dof, p = chi_square_categorical(["a", "b"] * 50, ["a", "b"] * 50)
        self.assertAlmostEqual(stat, 0.0)
        self.assertEqual(dof, 1)
        self.assertEqual(p, 1.0)

    def test_chi2_strong_shift_small_p(self):
        ref = ["a"] * 900 + ["b"] * 100
        cur = ["a"] * 100 + ["b"] * 900
        stat, _, p = chi_square_categorical(ref, cur)
        self.assertGreater(stat, 100)
        self.assertLess(p, 1e-10)

    def test_new_category_is_caught(self):
        ref = ["a", "b"] * 100
        cur = ["a", "c"] * 100  # b vanished, c appeared
        self.assertGreater(total_variation(ref, cur), 0.25)


class TestGate(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        self.baseline = {
            "score": [rng.gauss(50, 10) for _ in range(2000)],
            "channel": rng.choices(["web", "api"], weights=[0.6, 0.4], k=2000),
            "label": ["yes" if rng.random() < 0.5 else "no"
                      for _ in range(2000)],
        }

    def test_identical_dataset_passes(self):
        report = evaluate_drift(self.baseline, dict(self.baseline),
                                label_feature="label")
        self.assertEqual(report.decision, "PASS")
        self.assertEqual(report.worst_offenders, [])

    def test_shifted_numeric_fails_and_names_feature(self):
        cur = dict(self.baseline)
        cur["score"] = [v + 40 for v in self.baseline["score"]]
        report = evaluate_drift(self.baseline, cur, label_feature="label")
        self.assertEqual(report.decision, "FAIL")
        self.assertEqual(report.features[0].name, "score")
        self.assertEqual(report.features[0].status, "FAIL")

    def test_label_balance_shift_fails(self):
        cur = dict(self.baseline)
        cur["label"] = ["yes"] * 1900 + ["no"] * 100
        report = evaluate_drift(self.baseline, cur, label_feature="label")
        self.assertEqual(report.decision, "FAIL")
        label = next(f for f in report.features if f.name == "label")
        self.assertEqual(label.kind, "label")
        self.assertEqual(label.status, "FAIL")

    def test_missing_rate_shift_fails(self):
        cur = dict(self.baseline)
        cur["channel"] = [None] * 800 + self.baseline["channel"][800:]
        report = evaluate_drift(self.baseline, cur)
        self.assertEqual(report.decision, "FAIL")
        channel = next(f for f in report.features if f.name == "channel")
        self.assertAlmostEqual(channel.missing_cur, 0.4)

    def test_moderate_shift_warns_not_fails(self):
        # Channel share 60/40 -> 72/28: TV = 0.12, inside warn band.
        cur = dict(self.baseline)
        cur["channel"] = ["web"] * 1440 + ["api"] * 560
        report = evaluate_drift(self.baseline, cur)
        self.assertEqual(report.decision, "WARN")

    def test_nan_counts_as_missing_not_crash(self):
        cur = dict(self.baseline)
        cur["score"] = [float("nan")] * 100 + self.baseline["score"][100:]
        report = evaluate_drift(self.baseline, cur)
        score = next(f for f in report.features if f.name == "score")
        self.assertAlmostEqual(score.missing_cur, 0.05)

    def test_worst_offenders_sorted_first(self):
        cur = dict(self.baseline)
        cur["score"] = [v + 40 for v in self.baseline["score"]]
        cur["channel"] = ["web"] * 1440 + ["api"] * 560
        report = evaluate_drift(self.baseline, cur)
        self.assertEqual([f.status for f in report.features[:2]],
                         ["FAIL", "WARN"])


class TestValidation(unittest.TestCase):
    def test_empty_dataset_raises(self):
        with self.assertRaises(ValueError):
            evaluate_drift({}, {"a": [1]})
        with self.assertRaises(ValueError):
            evaluate_drift({"a": []}, {"a": []})

    def test_schema_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate_drift({"a": [1, 2]}, {"a": [1, 2], "b": [3, 4]})
        with self.assertRaises(ValueError):
            evaluate_drift({"a": [1, 2], "b": [3, 4]}, {"a": [1, 2]})

    def test_inf_raises_naming_feature(self):
        with self.assertRaises(ValueError) as ctx:
            evaluate_drift({"a": [1.0, 2.0]}, {"a": [1.0, float("inf")]})
        self.assertIn("'a'", str(ctx.exception))

    def test_mismatched_column_lengths_raise(self):
        with self.assertRaises(ValueError):
            evaluate_drift({"a": [1, 2], "b": [1]}, {"a": [1, 2], "b": [1, 2]})

    def test_all_missing_feature_raises(self):
        with self.assertRaises(ValueError):
            evaluate_drift({"a": [1, 2]}, {"a": [None, None]})

    def test_bad_thresholds_raise(self):
        with self.assertRaises(ValueError):
            Thresholds(psi_warn=0.25, psi_fail=0.10)
        with self.assertRaises(ValueError):
            Thresholds(bins=1)

    def test_rows_to_columns_missing_key_is_none(self):
        cols = rows_to_columns([{"a": 1, "b": 2}, {"a": 3}])
        self.assertEqual(cols, {"a": [1, 3], "b": [2, None]})


if __name__ == "__main__":
    unittest.main()
