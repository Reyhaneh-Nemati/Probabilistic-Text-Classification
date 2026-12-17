import unittest

import numpy as np

from sms_spam.descriptive import (
    binary_counts, conditional_probability, covariance, entropy, expectation,
    independence_check, joint_probability, marginals, mutual_information, standard_deviation, variance,
)


class DescriptiveTests(unittest.TestCase):
    def test_independence_check_and_tolerance(self):
        independent = independence_check(joint_probability([[3, 1], [6, 2]]))
        self.assertTrue(independent["independent_within_tolerance"])
        np.testing.assert_allclose(independent["difference"], 0, atol=1e-12)
        dependent = independence_check(joint_probability([[1, 0], [0, 1]]))
        self.assertFalse(dependent["independent_within_tolerance"])
        np.testing.assert_allclose(dependent["expected_joint"], [[.25, .25], [.25, .25]])
        self.assertAlmostEqual(dependent["max_absolute_difference"], .25)
        self.assertTrue(independence_check(joint_probability([[1, 0], [0, 1]]), atol=.25)["independent_within_tolerance"])

    def test_independence_check_rejects_invalid_input(self):
        for joint in ([[1, -1], [0, 1]], [[0, 0], [0, 0]], [[float("nan"), 1]]):
            with self.assertRaises(ValueError):
                independence_check(joint)
        with self.assertRaises(ValueError):
            independence_check([[1]], atol=-1)

    def test_population_moments(self):
        self.assertEqual(expectation([1, 3]), 2)
        self.assertEqual(variance([1, 3]), 1)
        self.assertEqual(standard_deviation([1, 3]), 1)
        self.assertEqual(variance([7, 7]), 0)
        self.assertEqual(covariance([1, 3], [4, 0]), -2)

    def test_probabilities_from_paired_counts(self):
        counts = binary_counts([0, 0, 0, 1], [0, 1, 1, 1])
        np.testing.assert_array_equal(counts, [[1, 2], [0, 1]])
        joint = joint_probability(counts)
        self.assertAlmostEqual(joint.sum(), 1)
        self.assertTrue((joint >= 0).all())
        px, py = marginals(joint)
        np.testing.assert_allclose(px, [0.75, 0.25])
        np.testing.assert_allclose(py, [0.25, 0.75])
        np.testing.assert_allclose(conditional_probability(joint), [[1 / 3, 2 / 3], [0, 1]])

    def test_zero_mass_and_information(self):
        joint = joint_probability([[2, 1], [0, 0]])
        self.assertTrue(np.isnan(conditional_probability(joint)[1]).all())
        self.assertEqual(entropy([1, 0]), 0)
        self.assertAlmostEqual(mutual_information(joint_probability([[1, 1], [1, 1]])), 0)
        self.assertAlmostEqual(mutual_information(joint_probability([[1, 0], [0, 1]])), 1)
        with self.assertRaises(ValueError):
            joint_probability([[0, 0], [0, 0]])
