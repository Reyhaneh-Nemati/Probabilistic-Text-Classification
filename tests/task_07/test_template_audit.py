import importlib
import unittest

import numpy as np


experiment = importlib.import_module("experiments.07_paired_validation")


class TemplateAuditTests(unittest.TestCase):
    def test_only_eligible_close_templates_match_development(self):
        development = [["call", "now", "free", "prize", "today"], ["short", "message"]]
        test = [
            ["call", "now", "free", "prize"],            # Jaccard 4/5.
            ["call", "now", "free", "offer"],            # Jaccard 3/6.
            ["short", "message"],                      # Below the minimum token count.
        ]
        np.testing.assert_array_equal(experiment.template_matches(test, development), [True, False, False])
