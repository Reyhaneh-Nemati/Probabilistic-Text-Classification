import math
import unittest

import numpy as np

from sms_spam.naive_bayes import NaiveBayes, dirichlet_predictive, posterior_from_log_scores


class NaiveBayesTests(unittest.TestCase):
    def setUp(self):
        self.vocab = {"call": 0, "free": 1, "win": 2}
        self.docs = [["call", "call"], ["call", "free"], ["free", "win", "win"]]
        self.labels = [0, 0, 1]

    def fit(self, kind, estimator="mean", alpha=1):
        return NaiveBayes(self.vocab, kind, estimator, alpha).fit(self.docs, self.labels)

    def test_bernoulli_presence_and_absence(self):
        model = self.fit("bernoulli")
        # Hand-compute likelihoods for free present and call/win absent.
        ham = (2 / 3) * (1 / 4) * (2 / 4) * (3 / 4)
        spam = (1 / 3) * (2 / 3) * (2 / 3) * (1 / 3)
        total = ham + spam
        np.testing.assert_allclose(model.predict_proba(["free"]), [ham / total, spam / total])
        np.testing.assert_allclose(model.predict_proba(["free", "free"]), model.predict_proba(["free"]))
        np.testing.assert_allclose(model.predict_proba(["unknown"]), model.predict_proba([]))

    def test_multinomial_estimators(self):
        mle = self.fit("multinomial", "mle")
        map_model = self.fit("multinomial", "map", alpha=2)
        mean = self.fit("multinomial", alpha=2)
        np.testing.assert_allclose(mle.probabilities, [[3/4, 1/4, 0], [0, 1/3, 2/3]])
        np.testing.assert_allclose(map_model.probabilities, [[4/7, 2/7, 1/7], [1/6, 2/6, 3/6]])
        np.testing.assert_allclose(mean.probabilities, [[5/10, 3/10, 2/10], [2/9, 3/9, 4/9]])
        self.assertGreater(mean.predict_proba(["win", "win"])[1], mean.predict_proba(["win"])[1])
        with self.assertRaisesRegex(ValueError, "Interior MAP"):
            self.fit("multinomial", "map", alpha=1)

    def test_tiny_bernoulli_smoothing_preserves_absence_probability(self):
        model = NaiveBayes({"word": 0}, "bernoulli", alpha=1e-20).fit([["word"], []], [0, 1])
        probability = model.predict_proba([])[0]
        self.assertGreater(probability, 0)
        self.assertAlmostEqual(probability / 1e-20, 1.0)

    def test_impossible_and_unknown_tokens(self):
        mle = self.fit("multinomial", "mle")
        np.testing.assert_allclose(mle.predict_proba(["unknown"]), [2/3, 1/3])
        np.testing.assert_array_equal(mle.predict_proba(["win"]), [0, 1])
        with self.assertRaisesRegex(ValueError, "zero likelihood"):
            mle.predict_proba(["call", "win"])

    def test_integrated_prediction_matches_hand_calculation(self):
        parameters = np.array([2.0, 1.0])
        for _ in range(2):
            self.assertAlmostEqual(math.exp(dirichlet_predictive([0, 0], parameters)), (2/3) * (3/4))
        np.testing.assert_array_equal(parameters, [2, 1])
        model = self.fit("multinomial", alpha=2)
        ham = (2/3) * (2/10) * (3/11)
        spam = (1/3) * (4/9) * (5/10)
        self.assertAlmostEqual(model.predict_proba(["win", "win"], integrated=True)[1], spam / (ham + spam))

    def test_stable_normalization_and_long_message(self):
        np.testing.assert_allclose(posterior_from_log_scores([-10000, -10000]), [0.5, 0.5])
        model = self.fit("multinomial", alpha=2)
        probability = model.predict_proba(["win"] * 5000)
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue((probability >= 0).all())
        self.assertAlmostEqual(probability.sum(), 1)
