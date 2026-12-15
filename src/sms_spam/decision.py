"""Cost-based binary decisions for spam filtering."""

import numpy as np

from sms_spam.metrics import classification_metrics


def cost_threshold(false_positive_cost, false_negative_cost):
    costs = [false_positive_cost, false_negative_cost]
    if not np.isfinite(costs).all() or min(costs) < 0 or sum(costs) <= 0:
        raise ValueError("Use finite nonnegative costs with a positive sum")
    return false_positive_cost / sum(costs)


def empirical_cost(labels, probabilities, threshold, false_positive_cost, false_negative_cost):
    counts = classification_metrics(labels, probabilities, threshold)
    fp = counts["false_positive"]
    fn = counts["false_negative"]
    total = false_positive_cost * fp + false_negative_cost * fn
    return {"false_positive": fp, "false_negative": fn, "total": total, "mean": total / len(labels)}
