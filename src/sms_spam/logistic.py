"""Binary logistic regression with NumPy and explicit gradient updates."""

import numpy as np


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=float)))


def binary_cross_entropy(logits, labels):
    # y=1 uses softplus(-z), y=0 uses softplus(z).
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    signed_logits = np.where(labels == 1, -logits, logits)
    return float(np.mean(np.logaddexp(0.0, signed_logits)))


def objective(features, labels, weights, bias, l2=0.0):
    logits = features @ weights + bias
    return binary_cross_entropy(logits, labels) + l2 * (weights @ weights) / 2


def gradient(features, labels, weights, bias, l2=0.0):
    residual = sigmoid(features @ weights + bias) - labels
    weight_gradient = features.T @ residual / len(labels) + l2 * weights
    bias_gradient = float(residual.mean())
    return weight_gradient, bias_gradient


def hessian(features, weights, bias, l2=0.0):
    """Hessian with the intercept last. Intended for small design matrices."""
    p = sigmoid(features @ weights + bias)
    augmented = np.column_stack((features, np.ones(len(features))))
    curvature = p * (1 - p)
    result = augmented.T @ (curvature[:, None] * augmented) / len(features)
    result[:-1, :-1] += l2 * np.eye(len(weights))
    return result


def finite_difference_gradient(features, labels, weights, bias, l2=0.0, step=1e-5):
    parameters = np.append(weights, bias)
    numerical = np.zeros_like(parameters)
    for index in range(len(parameters)):
        upper = parameters.copy()
        lower = parameters.copy()
        upper[index] += step
        lower[index] -= step
        high = objective(features, labels, upper[:-1], upper[-1], l2)
        low = objective(features, labels, lower[:-1], lower[-1], l2)
        numerical[index] = (high - low) / (2 * step)
    return numerical


class LogisticRegression:
    def __init__(self, learning_rate, epochs, l2=0.0, batch_size=None, seed=42):
        if not np.isfinite(learning_rate) or learning_rate <= 0 or epochs < 1:
            raise ValueError("Use a positive finite learning rate and at least one epoch")
        if not np.isfinite(l2) or l2 < 0 or (batch_size is not None and batch_size < 1):
            raise ValueError("Use nonnegative finite L2 and a positive batch size")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.batch_size = batch_size
        self.seed = seed

    def _update(self, features, labels):
        dw, db = gradient(features, labels, self.weights, self.bias, self.l2)
        self.weights -= self.learning_rate * dw
        self.bias -= self.learning_rate * db

    def fit(self, features, labels):
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels, dtype=float)
        if (features.ndim != 2 or labels.shape != (len(features),)
                or not len(labels) or not np.isin(labels, [0, 1]).all()):
            raise ValueError("Expected a feature matrix and aligned binary labels")
        self.weights = np.zeros(features.shape[1])
        self.bias = 0.0
        self.losses = [objective(features, labels, self.weights, self.bias, self.l2)]
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            if self.batch_size is None:
                self._update(features, labels)
            else:
                order = rng.permutation(len(labels))
                for start in range(0, len(labels), self.batch_size):
                    indices = order[start:start + self.batch_size]
                    self._update(features[indices], labels[indices])
            self.losses.append(objective(features, labels, self.weights, self.bias, self.l2))
        return self

    def decision_function(self, features):
        return features @ self.weights + self.bias

    def predict_proba(self, features):
        return sigmoid(self.decision_function(features))
