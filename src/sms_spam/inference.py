"""Paired confidence intervals and exact tests for binary predictions."""

import math
from statistics import NormalDist

import numpy as np


def align_predictions(labels_by_id, first_by_id, second_by_id):
    if labels_by_id.keys() != first_by_id.keys() or labels_by_id.keys() != second_by_id.keys():
        raise ValueError("Labels and both models must cover the same message IDs")
    ids = sorted(labels_by_id)
    labels = np.array([labels_by_id[message_id] for message_id in ids])
    first = np.array([first_by_id[message_id] for message_id in ids])
    second = np.array([second_by_id[message_id] for message_id in ids])
    return labels, first, second


def paired_clt_interval(differences, level=0.95):
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or differences.size < 2:
        raise ValueError("A CLT interval needs at least two paired differences")
    mean = float(differences.mean())
    se = float(differences.std(ddof=1) / np.sqrt(differences.size))
    margin = NormalDist().inv_cdf((1 + level) / 2) * se
    return {"difference": mean, "standard_error": se, "interval": [mean - margin, mean + margin]}


def _f1_from_counts(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)


def bootstrap_intervals(labels, first, second, rng, repetitions=10000, groups=None):
    """Resample matched messages, or matched groups, and recompute both differences."""
    truth = np.asarray(labels, dtype=bool)
    first = np.asarray(first, dtype=bool)
    second = np.asarray(second, dtype=bool)
    if truth.ndim != 1 or truth.size == 0 or first.shape != truth.shape or second.shape != truth.shape:
        raise ValueError("Expected aligned nonempty vectors")

    # Encode additive counts so each resample can recompute accuracy and F1.
    accuracy_difference = (first == truth).astype(int) - (second == truth).astype(int)
    counts = np.column_stack((
        np.ones(len(truth), dtype=int), accuracy_difference,
        first & truth, first & ~truth, ~first & truth,
        second & truth, second & ~truth, ~second & truth,
    ))
    if groups is not None:
        if np.shape(groups) != truth.shape:
            raise ValueError("Expected one group ID per message")
        unique_groups, group_indices = np.unique(groups, return_inverse=True)
        group_counts = np.zeros((len(unique_groups), counts.shape[1]), dtype=int)
        np.add.at(group_counts, group_indices, counts)
        counts = group_counts

    accuracy_draws = np.empty(repetitions)
    f1_draws = np.empty(repetitions)
    # Process small batches to avoid allocating all 10,000 resamples at once.
    for start in range(0, repetitions, 250):
        end = min(start + 250, repetitions)
        indices = rng.integers(len(counts), size=(end - start, len(counts)))
        totals = counts[indices].sum(axis=1)
        size, difference, tp_a, fp_a, fn_a, tp_b, fp_b, fn_b = totals.T
        accuracy_draws[start:end] = difference / size
        f1_draws[start:end] = _f1_from_counts(tp_a, fp_a, fn_a) - _f1_from_counts(tp_b, fp_b, fn_b)
    return {
        "accuracy_interval": np.quantile(accuracy_draws, [0.025, 0.975]).tolist(),
        "f1_interval": np.quantile(f1_draws, [0.025, 0.975]).tolist(),
    }


def mcnemar(first_correct, second_correct):
    first_correct = np.asarray(first_correct, dtype=bool)
    second_correct = np.asarray(second_correct, dtype=bool)
    if first_correct.ndim != 1 or first_correct.size == 0 or first_correct.shape != second_correct.shape:
        raise ValueError("Expected aligned nonempty correctness vectors")
    first_only = int(np.sum(first_correct & ~second_correct))
    second_only = int(np.sum(~first_correct & second_correct))
    discordant = first_only + second_only
    tail = sum(math.comb(discordant, k) for k in range(min(first_only, second_only) + 1))
    p_value = min(1.0, 2 * tail / (2 ** discordant))
    return {"first_only_correct": first_only, "second_only_correct": second_only, "p_value": p_value}


def bonferroni(p_value, comparisons, family_alpha=0.05):
    """Adjust one p-value for a prespecified family of comparisons."""
    if not isinstance(comparisons, (int, np.integer)) or isinstance(comparisons, (bool, np.bool_)) or comparisons < 1:
        raise ValueError("The number of comparisons must be a positive integer")
    if not np.isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError("The p-value must be finite and between zero and one")
    if not np.isfinite(family_alpha) or not 0 < family_alpha < 1:
        raise ValueError("Family alpha must be finite and strictly between zero and one")
    adjusted = min(1.0, float(p_value) * comparisons)
    return {
        "adjusted_p_value": adjusted,
        "per_test_alpha": family_alpha / comparisons,
        "reject": adjusted <= family_alpha,
    }


def mcnemar_power(discordant, alpha, alternative):
    """Compute actual size and power conditional on a fixed discordant count."""
    if not (0 < alpha < 1 and 0 < alternative < 1) or discordant < 0:
        raise ValueError("Expected a nonnegative count and probabilities strictly between zero and one")
    cumulative = 0
    cutoff = -1
    for k in range(discordant // 2 + 1):
        cumulative += math.comb(discordant, k)
        if 2 * cumulative / (2 ** discordant) > alpha:
            break
        cutoff = k

    rejected = [k for k in range(discordant + 1) if min(k, discordant - k) <= cutoff]
    null_size = sum(math.comb(discordant, k) for k in rejected) / (2 ** discordant)
    power = math.fsum(
        math.exp(math.log(math.comb(discordant, k)) + k * math.log(alternative)
                 + (discordant - k) * math.log1p(-alternative))
        for k in rejected
    )
    power = min(1.0, power)
    return {
        "reject_at_or_below": cutoff if rejected else None,
        "reject_at_or_above": discordant - cutoff if rejected else None,
        "actual_type_i_error": null_size,
        "type_ii_error": 1 - power,
        "power": power,
    }
