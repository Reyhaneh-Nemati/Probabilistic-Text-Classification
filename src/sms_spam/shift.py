"""Correct spam logits when only the class prior changes."""

import numpy as np


def correct_logits(logits, source_prior, target_prior):
    """Return log-odds after replacing the source prior with the target prior."""
    if not (0 < source_prior < 1 and 0 < target_prior < 1):
        raise ValueError("Both spam priors must be strictly between zero and one")
    source_log_odds = np.log(source_prior) - np.log1p(-source_prior)
    target_log_odds = np.log(target_prior) - np.log1p(-target_prior)
    return np.asarray(logits, dtype=float) + (target_log_odds - source_log_odds)
