import math
import unittest

import numpy as np

from sms_spam.logistic import sigmoid
from sms_spam.sampling import importance_estimate, importance_weights, mixture_moments, sample_class_indices
from sms_spam.shift import correct_logits


class ShiftAndSamplingTests(unittest.TestCase):
    def test_equal_priors_leave_logits_unchanged(self):
        np.testing.assert_array_equal(correct_logits([-2, 0, 3], 0.2, 0.2), [-2, 0, 3])

    def test_prior_odds_correction(self):
        source_logit = math.log(0.4 / 0.6)
        self.assertAlmostEqual(sigmoid(correct_logits(source_logit, 0.2, 0.5)), 8 / 11)

    def test_sampling_respects_fixed_class_pools(self):
        labels = np.array([0, 1, 0, 1])
        rng = np.random.default_rng(42)
        for label in (0, 1):
            indices = sample_class_indices(labels, label, 30, rng)
            self.assertEqual(len(indices), 30)
            self.assertTrue((labels[indices] == label).all())

    def test_weighted_mean_matches_exact_target_mean(self):
        # A proposal sample with exact frequencies Q=(3/4, 1/4).
        weights = importance_weights([0.5, 0.5], [0.75, 0.25])
        self.assertAlmostEqual(importance_estimate([1, 1, 1, 3], [0, 0, 0, 1], weights), 2)
        unit = importance_weights([0.75, 0.25], [0.75, 0.25])
        np.testing.assert_array_equal(unit, [1, 1])
        self.assertEqual(importance_estimate([1, 1, 1, 3], [0, 0, 0, 1], unit), 1.5)

    def test_missing_proposal_support_raises(self):
        with self.assertRaisesRegex(ValueError, "lacks support"):
            importance_weights([0.5, 0.5], [1, 0])

    def test_total_expectation_and_variance(self):
        moments = mixture_moments([0.2, 0.8])
        for name, expected in {
            "mean": 0.5, "marginal_variance": 0.25, "mean_conditional_variance": 0.16,
            "variance_of_conditional_means": 0.09, "total_variance": 0.25,
        }.items():
            self.assertAlmostEqual(moments[name], expected)
