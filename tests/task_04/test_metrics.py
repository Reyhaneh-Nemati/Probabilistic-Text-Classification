import math
import unittest

import numpy as np

from sms_spam.metrics import (
    binary_log_loss, brier_score, classification_metrics, expected_calibration_error,
    kl_divergence, prior_baseline,
)


class MetricsTests(unittest.TestCase):
    def test_confusion_counts_and_classification_metrics(self):
        result = classification_metrics([1, 1, 0, 0, 0], [0.8, 0.5, 0.9, 0.7, 0.2])
        self.assertEqual(result, {
            "true_positive": 1, "false_positive": 2, "true_negative": 1, "false_negative": 1,
            "accuracy": 2 / 5, "precision": 1 / 3, "recall": 1 / 2, "f1": 2 / 5,
        })

    def test_metrics_when_no_positive_labels_or_predictions(self):
        result = classification_metrics([0, 0], [0, 0.1])
        self.assertEqual(result["accuracy"], 1)
        for name in ("precision", "recall", "f1"):
            self.assertEqual(result[name], 0)

    def test_probability_scores(self):
        labels = [0, 1]
        self.assertAlmostEqual(binary_log_loss(labels, [0.25, 0.75]), -math.log(0.75))
        self.assertAlmostEqual(brier_score(labels, [0.25, 0.75]), 0.0625)
        self.assertEqual(binary_log_loss(labels, [0, 1]), 0)
        self.assertEqual(brier_score(labels, [0, 1]), 0)
        self.assertEqual(binary_log_loss(labels, [1, 0]), math.inf)
        self.assertEqual(brier_score(labels, [1, 0]), 1)

    def test_ece_weights_bins_and_includes_one(self):
        # Two examples in the lower bin, one in the upper. The upper endpoint is included.
        self.assertAlmostEqual(expected_calibration_error([0, 1, 0], [0, 0.25, 1], bins=2), 7 / 12)

    def test_baseline_uses_training_prior(self):
        np.testing.assert_array_equal(prior_baseline([0, 0, 0, 1], 2), [0.25, 0.25])

    def test_kl_with_known_distributions(self):
        p = [0.75, 0.25]
        self.assertEqual(kl_divergence(p, p), 0)
        expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        self.assertAlmostEqual(kl_divergence(p, [0.5, 0.5]), expected)
        self.assertGreater(expected, 0)
        self.assertEqual(kl_divergence([1, 0], [1, 0]), 0)
        self.assertEqual(kl_divergence(p, [1, 0]), math.inf)
        with self.assertRaises(ValueError):
            kl_divergence(p, [0.5, 0.25])
