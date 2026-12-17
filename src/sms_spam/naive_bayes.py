"""Bernoulli and Multinomial Naive Bayes for binary text classification."""

from collections import Counter

import numpy as np


def posterior_from_log_scores(scores):
    """Normalize scores in class order [ham, spam]."""
    scores = np.asarray(scores, dtype=float)
    maximum = scores.max()
    if np.isneginf(maximum):
        raise ValueError("The message has zero likelihood under every class")
    weights = np.exp(scores - maximum)
    return weights / weights.sum()


def dirichlet_predictive(tokens, parameters):
    """Return the log probability of an ordered sequence under one class."""
    counts = parameters.copy()
    total = counts.sum()
    score = 0.0
    for token in tokens:
        score += np.log(counts[token] / total)
        counts[token] += 1
        total += 1
    return score


class NaiveBayes:
    def __init__(self, vocabulary, kind, estimator="mean", alpha=1.0):
        if not vocabulary or kind not in {"bernoulli", "multinomial"}:
            raise ValueError("Expected a nonempty vocabulary and a supported model kind")
        if estimator not in {"mle", "map", "mean"} or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Expected a supported estimator and positive finite alpha")
        if kind == "bernoulli" and estimator != "mean":
            raise ValueError("This Bernoulli model uses Beta posterior mean smoothing")
        self.vocabulary = vocabulary
        self.kind = kind
        self.estimator = estimator
        self.alpha = alpha

    def _indices(self, document):
        return [self.vocabulary[word] for word in document if word in self.vocabulary]

    def fit(self, documents, labels):
        if len(documents) != len(labels) or set(labels) != {0, 1}:
            raise ValueError("Training requires aligned documents from both binary classes")
        class_counts = np.bincount(labels, minlength=2)
        self.log_prior = np.log(class_counts / len(labels))
        counts = np.zeros((2, len(self.vocabulary)), dtype=float)

        for document, label in zip(documents, labels):
            indices = self._indices(document)
            if self.kind == "bernoulli":
                for index in set(indices):
                    counts[label, index] += 1
            else:
                for index, count in Counter(indices).items():
                    counts[label, index] += count

        if self.kind == "bernoulli":
            # Compute both outcomes from their counts so a rounded presence of 1
            # does not erase the smoothed absence probability.
            class_sizes = class_counts[:, None]
            log_total = np.logaddexp(np.log(class_sizes), np.log(self.alpha) + np.log(2))
            self.log_probabilities = np.log(counts + self.alpha) - log_total
            self.log_absence = np.log(class_sizes - counts + self.alpha) - log_total
            self.probabilities = np.exp(self.log_probabilities)
        else:
            self.posterior_parameters = counts + self.alpha
            adjusted = counts
            if self.estimator == "mean":
                adjusted = self.posterior_parameters
            elif self.estimator == "map":
                if (self.posterior_parameters <= 1).any():
                    raise ValueError("Interior MAP requires all posterior parameters to exceed one")
                adjusted = self.posterior_parameters - 1
            totals = adjusted.sum(axis=1, keepdims=True)
            if (totals == 0).any():
                raise ValueError("Multinomial MLE requires at least one known token per class")
            self.probabilities = adjusted / totals

            with np.errstate(divide="ignore"):
                self.log_probabilities = np.log(self.probabilities)
        return self

    def log_scores(self, document, *, integrated=False):
        indices = self._indices(document)
        if integrated:
            if self.kind != "multinomial":
                raise ValueError("Integrated sequence prediction requires Multinomial Naive Bayes")
            return self.log_prior + np.array([
                dirichlet_predictive(indices, parameters) for parameters in self.posterior_parameters
            ])
        if self.kind == "bernoulli":
            present = set(indices)
            scores = self.log_prior.copy()
            for index in range(len(self.vocabulary)):
                if index in present:
                    scores += self.log_probabilities[:, index]
                else:
                    scores += self.log_absence[:, index]
            return scores
        return self.log_prior + self.log_probabilities[:, indices].sum(axis=1)

    def predict_proba(self, document, *, integrated=False):
        return posterior_from_log_scores(self.log_scores(document, integrated=integrated))
