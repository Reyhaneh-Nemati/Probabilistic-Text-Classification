import unittest

import numpy as np

from sms_spam.features import count_matrix
from sms_spam.logistic import (
    LogisticRegression, binary_cross_entropy, finite_difference_gradient,
    gradient, hessian, objective, sigmoid,
)
from sms_spam.naive_bayes import posterior_from_log_scores


class LogisticTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1., 0.], [0., 2.], [1., 1.]])
        self.y = np.array([0, 1, 1])
        self.w = np.array([0.3, -0.2])
        self.b = 0.1

    def test_feature_counts(self):
        x = count_matrix([["win", "win", "oov"], [], ["call"]], {"call": 0, "win": 1})
        np.testing.assert_array_equal(x, [[0, 2], [0, 0], [1, 0]])

    def test_stable_sigmoid_and_binary_loss(self):
        np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
        self.assertAlmostEqual(binary_cross_entropy([0, 0], [0, 1]), np.log(2))
        self.assertAlmostEqual(binary_cross_entropy([1000, -1000], [0, 1]), 1000)
        self.assertAlmostEqual(binary_cross_entropy([1000, -1000], [1, 0]), 0)
        self.assertAlmostEqual(
            objective(self.x, self.y, self.w, self.b, 0.4)
            - objective(self.x, self.y, self.w, self.b), 0.026
        )

    def test_gradient_matches_finite_differences(self):
        for l2 in (0.0, 0.4):
            dw, db = gradient(self.x, self.y, self.w, self.b, l2)
            numeric = finite_difference_gradient(self.x, self.y, self.w, self.b, l2)
            np.testing.assert_allclose(np.append(dw, db), numeric, rtol=0, atol=1e-8)

    def test_hessian_matches_hand_calculation_and_is_psd(self):
        x = np.array([[0.], [2.]])
        actual = hessian(x, np.array([0.]), 0., l2=0.3)
        np.testing.assert_allclose(actual, [[0.8, 0.25], [0.25, 0.25]])
        np.testing.assert_allclose(actual, actual.T)
        self.assertTrue((np.linalg.eigvalsh(actual) >= -1e-12).all())

    def test_trainers_reduce_loss_and_repeat(self):
        x = np.array([[-2.], [-1.], [1.], [2.], [3.]])
        y = np.array([0, 0, 1, 1, 1])
        for size in (None, 2):
            model = LogisticRegression(0.3, 10, batch_size=size).fit(x, y)
            again = LogisticRegression(0.3, 10, batch_size=size).fit(x, y)
            self.assertLess(model.losses[-1], model.losses[0])
            self.assertEqual(len(model.losses), 11)
            np.testing.assert_array_equal(model.predict_proba(x) > 0.5, y)
            np.testing.assert_allclose(model.losses, again.losses)

    def test_batch_and_full_size_minibatch_match(self):
        batch = LogisticRegression(0.5, 1).fit(self.x, self.y)
        sgd = LogisticRegression(0.5, 1, batch_size=3).fit(self.x, self.y)
        np.testing.assert_allclose(batch.weights, [0, 1/4])
        self.assertAlmostEqual(batch.bias, 1/12)
        np.testing.assert_allclose(batch.weights, sgd.weights)
        self.assertAlmostEqual(batch.bias, sgd.bias)

    def test_partial_minibatch_is_used(self):
        x = np.zeros((3, 1))
        y = np.ones(3)
        model = LogisticRegression(1, 1, batch_size=2).fit(x, y)
        # Two updates: first bias goes to 0.5, then the leftover row updates it again.
        self.assertAlmostEqual(model.bias, 0.5 + 1 - 1 / (1 + np.exp(-0.5)))

    def test_softmax_shift_invariance_and_sigmoid_connection(self):
        scores = np.array([-2., 1.])
        posterior = posterior_from_log_scores(scores)
        np.testing.assert_allclose(posterior, posterior_from_log_scores(scores + 500))
        self.assertAlmostEqual(posterior[1], sigmoid(scores[1] - scores[0]))
