"""Fit one temperature using validation log loss."""

import numpy as np

from sms_spam.logistic import binary_cross_entropy, sigmoid


def temperature_probabilities(logits, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return sigmoid(np.asarray(logits, dtype=float) / temperature)


def fit_temperature(logits, labels):
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    if (logits.ndim != 1 or logits.size == 0 or logits.shape != labels.shape
            or not np.isfinite(logits).all() or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Expected aligned finite logits and binary labels")
    best_temperature = 1.0
    best_loss = binary_cross_entropy(logits, labels)
    for temperature in 2.0 ** np.linspace(-4, 4, 161):
        loss = binary_cross_entropy(logits / temperature, labels)
        if loss < best_loss:
            best_temperature = float(temperature)
            best_loss = loss
    return best_temperature
