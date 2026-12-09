import unittest

from sms_spam.features import fit_vocabulary, tokenize


class FeatureTests(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(tokenize("FREE! win_2..."), ["free", "win", "2"])
        self.assertEqual(tokenize("..."), [])

    def test_vocabulary_fits_training_documents_only(self):
        training = [tokenize("Win, win free"), tokenize("Call")]
        held_out = tokenize("exclusive")
        vocabulary = fit_vocabulary(training)
        self.assertEqual(vocabulary, {"call": 0, "free": 1, "win": 2})
        self.assertNotIn(held_out[0], vocabulary)
