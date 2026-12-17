import unittest

from sms_spam.features import fit_vocabulary, tokenize


class FeatureTests(unittest.TestCase):
    def test_tokenizer_folds_case_and_splits_punctuation(self):
        self.assertEqual(tokenize("FREE! win_2..."), ["free", "win", "2"])

    def test_tokenizer_keeps_digits(self):
        self.assertEqual(tokenize("Text 0800 to win 2 prizes"), ["text", "0800", "to", "win", "2", "prizes"])

    def test_tokenizer_splits_at_apostrophes(self):
        self.assertEqual(tokenize("Don't say it’s free"), ["don", "t", "say", "it", "s", "free"])

    def test_tokenizer_handles_empty_input(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   "), [])
        self.assertEqual(tokenize("..."), [])

    def test_vocabulary_fits_training_documents_only(self):
        training = [tokenize("Win, win free"), tokenize("Call")]
        held_out = tokenize("exclusive")
        vocabulary = fit_vocabulary(training)
        self.assertEqual(vocabulary, {"call": 0, "free": 1, "win": 2})
        self.assertNotIn(held_out[0], vocabulary)
