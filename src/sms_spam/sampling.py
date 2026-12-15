"""Sampling checks for class-prior shift and model mixtures."""

import numpy as np


def sample_class_indices(labels, spam_prior, size, rng):
    """Draw from fixed ham/spam pools with replacement."""
    labels = np.asarray(labels)
    ham = np.flatnonzero(labels == 0)
    spam = np.flatnonzero(labels == 1)
    is_spam = rng.random(size) < spam_prior
    return np.where(is_spam, rng.choice(spam, size=size), rng.choice(ham, size=size))


def importance_weights(target, proposal):
    """Return target/proposal weights in matching outcome order."""
    target = np.asarray(target, dtype=float)
    proposal = np.asarray(proposal, dtype=float)
    if target.ndim != 1 or target.shape != proposal.shape:
        raise ValueError("Target and proposal must be aligned vectors")
    for distribution in (target, proposal):
        if not (distribution >= 0).all() or not np.isclose(distribution.sum(), 1):
            raise ValueError("Target and proposal must be probability distributions")
    if ((target > 0) & (proposal == 0)).any():
        raise ValueError("Proposal lacks support where target probability is positive")
    weights = np.zeros_like(target)
    covered = proposal > 0
    weights[covered] = target[covered] / proposal[covered]
    return weights


def importance_estimate(losses, classes, weights):
    """Average weighted losses across the last axis, one estimate per trial."""
    return np.mean(np.asarray(losses) * np.asarray(weights)[classes], axis=-1)


def mixture_moments(probabilities):
    """Moments of a binary outcome after choosing a model uniformly."""
    probabilities = np.asarray(probabilities, dtype=float)
    mean = float(probabilities.mean())
    within = float(np.mean(probabilities * (1 - probabilities)))
    between = float(np.var(probabilities))
    return {
        "mean": mean,
        "marginal_variance": mean * (1 - mean),
        "mean_conditional_variance": within,
        "variance_of_conditional_means": between,
        "total_variance": within + between,
    }
