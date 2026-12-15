import math
import unittest

import numpy as np

from sms_spam.calibration import fit_temperature, temperature_probabilities
from sms_spam.decision import cost_threshold, empirical_cost
from sms_spam.logistic import binary_cross_entropy, sigmoid
from sms_spam.metrics import expected_calibration_error, reliability_bins


class CalibrationAndDecisionTests(unittest.TestCase):
    def test_temperature_one_and_order(self):
        logits = np.array([-2.0, 0.0, 2.0])
        np.testing.assert_array_equal(temperature_probabilities(logits, 1), sigmoid(logits))
        probabilities = temperature_probabilities(logits, 2)
        self.assertTrue((np.diff(probabilities) > 0).all())
        np.testing.assert_array_equal(probabilities > 0.5, [False, False, True])

    def test_fit_temperature_matches_known_spam_rate(self):
        logits = np.array([2.0, 2.0, 2.0, 2.0])
        labels = [1, 1, 1, 0]
        temperature = fit_temperature(logits, labels)
        self.assertAlmostEqual(temperature, 2 / math.log(3), delta=0.04)
        self.assertLess(binary_cross_entropy(logits / temperature, labels),
                        binary_cross_entropy(logits, labels))

    def test_reliability_rows_match_ece(self):
        labels = [0, 1, 0]
        probabilities = [0, 0.25, 1]
        rows = reliability_bins(labels, probabilities, bins=2)
        self.assertEqual(rows, [
            {"bin": 0, "count": 2, "fraction": 2 / 3, "mean_probability": 0.125, "spam_rate": 0.5},
            {"bin": 1, "count": 1, "fraction": 1 / 3, "mean_probability": 1.0, "spam_rate": 0.0},
        ])
        self.assertAlmostEqual(expected_calibration_error(labels, probabilities, bins=2), 7 / 12)

    def test_bayes_threshold_and_empirical_cost(self):
        threshold = cost_threshold(10, 2)
        self.assertEqual(threshold, 5 / 6)
        labels = [1, 0, 1]
        probabilities = [0.8, 0.9, threshold]
        self.assertEqual(empirical_cost(labels, probabilities, threshold, 10, 2), {
            "false_positive": 1, "false_negative": 2, "total": 14, "mean": 14 / 3,
        })
        self.assertEqual(empirical_cost(labels, probabilities, 0.5, 10, 2), {
            "false_positive": 1, "false_negative": 0, "total": 10, "mean": 10 / 3,
        })
