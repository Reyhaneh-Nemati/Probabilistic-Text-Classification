from itertools import product
import unittest

import numpy as np

from sms_spam.inference import align_predictions, bonferroni, bootstrap_intervals, mcnemar, mcnemar_power, paired_clt_interval


class InferenceTests(unittest.TestCase):
    def test_bonferroni_adjustment_and_decision(self):
        result = bonferroni(0.01, 3, 0.05)
        self.assertAlmostEqual(result["adjusted_p_value"], 0.03)
        self.assertAlmostEqual(result["per_test_alpha"], 0.05 / 3)
        self.assertTrue(result["reject"])
        self.assertFalse(bonferroni(0.02, 3)["reject"])
        self.assertEqual(bonferroni(0.8, 3)["adjusted_p_value"], 1.0)
        self.assertTrue(bonferroni(0.05 / 3, 3)["reject"])

    def test_bonferroni_rejects_invalid_arguments(self):
        for p, count, alpha in [(-0.1, 3, 0.05), (float("nan"), 3, 0.05),
                                (0.1, 0, 0.05), (0.1, 1.5, 0.05),
                                (0.1, 3, 1.0)]:
            with self.assertRaises(ValueError):
                bonferroni(p, count, alpha)

    def test_alignment_uses_ids_and_checks_coverage(self):
        y, first, second = align_predictions({12: 1, 10: 0}, {10: 1, 12: 1}, {12: 0, 10: 0})
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(first, [1, 1])
        np.testing.assert_array_equal(second, [0, 0])
        with self.assertRaises(ValueError):
            align_predictions({12: 1}, {12: 1}, {15: 1})

    def test_clt_uses_paired_standard_error(self):
        result = paired_clt_interval([1, 0, -1, 0])
        self.assertEqual(result["difference"], 0)
        self.assertAlmostEqual(result["standard_error"], np.sqrt(1 / 6))
        np.testing.assert_allclose(result["interval"], [-1.9599639845 * np.sqrt(1 / 6), 1.9599639845 * np.sqrt(1 / 6)])

    def test_identical_predictions_have_zero_sized_intervals(self):
        labels, predictions = [0, 1, 1], [1, 1, 0]
        result = bootstrap_intervals(labels, predictions, predictions, np.random.default_rng(42), 500)
        self.assertEqual(result, {"accuracy_interval": [0, 0], "f1_interval": [0, 0]})
        exact = mcnemar([False, True, False], [False, True, False])
        self.assertEqual(exact["p_value"], 1)

    def test_group_resample_keeps_linked_messages_together(self):
        # Each group contains one win per model. Group resampling keeps the difference zero.
        labels, first, second = [1, 1, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0]
        result = bootstrap_intervals(labels, first, second, np.random.default_rng(42), 500, groups=[0, 0, 1, 1])
        self.assertEqual(result, {"accuracy_interval": [0, 0], "f1_interval": [0, 0]})

    def test_exact_mcnemar_tail_and_model_swap(self):
        first, second = [True] * 5, [False] * 5
        expected = 2 * (0.5 ** 5)
        self.assertEqual(mcnemar(first, second), {
            "first_only_correct": 5, "second_only_correct": 0, "p_value": expected,
        })
        self.assertEqual(mcnemar(second, first), {
            "first_only_correct": 0, "second_only_correct": 5, "p_value": expected,
        })

    def test_exact_power_and_type_i_error(self):
        # With six discordances at alpha 0.05, only all six in either direction reject.
        result = mcnemar_power(6, 0.05, 0.75)
        self.assertEqual(result["reject_at_or_below"], 0)
        self.assertEqual(result["reject_at_or_above"], 6)
        self.assertEqual(result["actual_type_i_error"], 2 / 64)
        self.assertLessEqual(result["actual_type_i_error"], 0.05)
        self.assertAlmostEqual(result["power"], 0.75 ** 6 + 0.25 ** 6)
        self.assertAlmostEqual(result["type_ii_error"] + result["power"], 1)
        self.assertEqual(mcnemar_power(0, 0.05, 0.75)["power"], 0)

    def test_exact_mcnemar_matches_enumeration(self):
        # Five wins out of six is as extreme as zero, one, five, or six wins.
        outcomes = list(product([0, 1], repeat=6))
        expected = sum(sum(outcome) in (0, 1, 5, 6) for outcome in outcomes) / len(outcomes)
        first = [True] * 5 + [False]
        second = [False] * 5 + [True]
        self.assertEqual(mcnemar(first, second)["p_value"], expected)

    def test_mcnemar_rejects_mismatched_pairs(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            mcnemar([True, False], [False])
