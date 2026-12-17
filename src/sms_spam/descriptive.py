"""Empirical moments and discrete probability summaries."""

import numpy as np


def _vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Expected a non-empty vector")
    return vector


def expectation(values) -> float:
    vector = _vector(values)
    return float(vector.sum() / vector.size)


def covariance(x, y) -> float:
    x, y = _vector(x), _vector(y)
    if x.shape != y.shape:
        raise ValueError("Covariance requires paired vectors of equal length")
    return expectation((x - expectation(x)) * (y - expectation(y)))


def variance(values) -> float:
    return covariance(values, values)


def standard_deviation(values) -> float:
    return float(np.sqrt(variance(values)))


def binary_counts(x, y) -> np.ndarray:
    """Count paired binary observations in rows for x and columns for y."""
    x, y = _vector(x), _vector(y)
    if x.shape != y.shape or not (np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("Expected paired binary observations")
    counts = np.zeros((2, 2), dtype=int)
    for row, column in zip(x.astype(int), y.astype(int)):
        counts[row, column] += 1
    return counts


def joint_probability(counts) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or not np.isfinite(counts).all() or (counts < 0).any() or counts.sum() == 0:
        raise ValueError("Expected a count table with positive total and finite nonnegative entries")
    return counts / counts.sum()


def marginals(joint) -> tuple[np.ndarray, np.ndarray]:
    return joint.sum(axis=1), joint.sum(axis=0)


def independence_check(joint, *, atol=1e-12):
    """Compare a joint distribution with the product of its marginals.

    This describes the supplied distribution; it is not a significance test.
    """
    joint = np.asarray(joint, dtype=float)
    if (joint.ndim != 2 or joint.size == 0 or not np.isfinite(joint).all()
            or (joint < 0).any() or not np.isclose(joint.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("Expected a finite nonnegative joint distribution summing to one")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    expected = np.outer(*marginals(joint))
    difference = joint - expected
    maximum = float(np.max(np.abs(difference)))
    return {
        "expected_joint": expected,
        "difference": difference,
        "max_absolute_difference": maximum,
        "independent_within_tolerance": maximum <= atol,
        "tolerance": float(atol),
    }


def conditional_probability(joint) -> np.ndarray:
    """Return P(column | row), with NaN for rows of zero probability."""
    row_mass, _ = marginals(joint)
    conditional = np.full(joint.shape, np.nan)
    for row, probability in enumerate(row_mass):
        if probability > 0:
            conditional[row] = joint[row] / probability
    return conditional


def entropy(probabilities) -> float:
    probabilities = np.asarray(probabilities)
    positive = probabilities[probabilities > 0]
    return float(-(positive * np.log2(positive)).sum())


def mutual_information(joint) -> float:
    independent = np.outer(*marginals(joint))
    observed = joint > 0
    return float((joint[observed] * np.log2(joint[observed] / independent[observed])).sum())
