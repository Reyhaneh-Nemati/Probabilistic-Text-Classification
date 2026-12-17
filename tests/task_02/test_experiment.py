import importlib
from math import log
import unittest

from sms_spam.data import Message
from sms_spam.naive_bayes import NaiveBayes


evaluate = importlib.import_module("experiments.02_naive_bayes").evaluate


class NaiveBayesExperimentTests(unittest.TestCase):
    def test_evaluate_counts_zero_likelihood_cases(self):
        model = NaiveBayes({"call": 0, "win": 1}, "multinomial", "mle")
        model.fit([["call"], ["win"]], [0, 1])
        messages = [Message(1, 0, "call"), Message(2, 0, "win"), Message(3, 1, "call win")]
        documents = [["call"], ["win"], ["call", "win"]]

        summary, rows = evaluate(model, documents, messages)

        self.assertEqual(summary, {
            "scored": 2,
            "all_classes_impossible": 1,
            "true_class_impossible_among_scored": 1,
            "accuracy_on_scored": 0.5,
            "mean_log_loss_on_scored": None,
        })
        self.assertEqual(rows, [
            {"id": 1, "spam_probability": 0.0},
            {"id": 2, "spam_probability": 1.0},
            {"id": 3, "spam_probability": None},
        ])

    def test_evaluate_averages_finite_true_label_losses(self):
        model = NaiveBayes({"call": 0, "win": 1}, "multinomial")
        model.fit([["call"], ["win"]], [0, 1])
        messages = [Message(1, 0, "call"), Message(2, 0, "win")]

        summary, _ = evaluate(model, [["call"], ["win"]], messages)

        # The true labels are both ham, with probabilities 2/3 and 1/3.
        self.assertAlmostEqual(summary["mean_log_loss_on_scored"], (-log(2 / 3) - log(1 / 3)) / 2)
