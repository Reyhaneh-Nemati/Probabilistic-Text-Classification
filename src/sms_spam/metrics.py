"""Task 04 metrics for binary labels and probability forecasts."""

import numpy as np


def _binary_inputs(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or labels.size == 0 or labels.shape != probabilities.shape:
        raise ValueError("Expected nonempty, aligned one-dimensional inputs")
    if not np.isin(labels, [0, 1]).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Expected binary labels and probabilities in [0, 1]")
    return labels, probabilities


def classification_metrics(labels, probabilities, threshold=0.5):
    labels, probabilities = _binary_inputs(labels, probabilities)
    predicted = probabilities > threshold
    tp = int(np.sum((labels == 1) & predicted))
    fp = int(np.sum((labels == 0) & predicted))
    tn = int(np.sum((labels == 0) & ~predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    return {
        "true_positive": tp, "false_positive": fp,
        "true_negative": tn, "false_negative": fn,
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def binary_log_loss(labels, probabilities):
    labels, probabilities = _binary_inputs(labels, probabilities)
    true_probabilities = np.where(labels == 1, probabilities, 1 - probabilities)
    if (true_probabilities == 0).any():
        return float("inf")
    return float(-np.log(true_probabilities).mean())


def brier_score(labels, probabilities):
    labels, probabilities = _binary_inputs(labels, probabilities)
    return float(np.mean((probabilities - labels) ** 2))


def expected_calibration_error(labels, probabilities, bins=10):
    rows = reliability_bins(labels, probabilities, bins)
    return sum(row["fraction"] * abs(row["mean_probability"] - row["spam_rate"]) for row in rows)


def reliability_bins(labels, probabilities, bins=10):
    """Summarize occupied equal-width bins of predicted spam probability."""
    labels, probabilities = _binary_inputs(labels, probabilities)
    if bins < 1:
        raise ValueError("Expected at least one bin")
    bin_ids = np.minimum((probabilities * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        in_bin = bin_ids == index
        count = int(in_bin.sum())
        if count:
            rows.append({
                "bin": index,
                "count": count,
                "fraction": count / len(labels),
                "mean_probability": float(probabilities[in_bin].mean()),
                "spam_rate": float(labels[in_bin].mean()),
            })
    return rows


def prior_baseline(train_labels, size):
    labels, _ = _binary_inputs(train_labels, train_labels)
    return np.full(size, labels.mean())


def kl_divergence(target, forecast):
    target = np.asarray(target, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if target.ndim != 1 or target.shape != forecast.shape:
        raise ValueError("Expected two distributions of the same shape")
    for distribution in (target, forecast):
        if not ((distribution >= 0) & (distribution <= 1)).all() or not np.isclose(distribution.sum(), 1):
            raise ValueError("Expected finite nonnegative probabilities that sum to one")
    positive = target > 0
    if (forecast[positive] == 0).any():
        return float("inf")
    terms = np.log(target[positive]) - np.log(forecast[positive])
    return float(np.sum(target[positive] * terms))
