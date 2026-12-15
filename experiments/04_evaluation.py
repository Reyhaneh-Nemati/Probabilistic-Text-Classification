"""Evaluate spam probabilities on the shared held-out test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.logistic import LogisticRegression
from sms_spam.metrics import (
    binary_log_loss, brier_score, classification_metrics, expected_calibration_error,
    kl_divergence, prior_baseline,
)
from sms_spam.naive_bayes import NaiveBayes

ROOT = Path(__file__).resolve().parents[1]


def known_distribution_example():
    # Two equally likely contexts. Each row orders outcomes as [ham, spam].
    target = np.array([[0.75, 0.25], [0.25, 0.75]])
    forecast = np.array([[0.60, 0.40], [0.40, 0.60]])
    marginal = target.mean(axis=0)
    baseline_loss = float(-np.sum(marginal * np.log(marginal)))
    conditional_entropy = float(-np.sum(target * np.log(target), axis=1).mean())
    forecast_loss = float(-np.sum(target * np.log(forecast), axis=1).mean())
    mean_kl = float(np.mean([kl_divergence(p, q) for p, q in zip(target, forecast)]))
    return {
        "target_by_context": target.tolist(),
        "forecast_by_context": forecast.tolist(),
        "baseline_cross_entropy": baseline_loss,
        "conditional_entropy": conditional_entropy,
        "forecast_cross_entropy": forecast_loss,
        "mutual_information": baseline_loss - conditional_entropy,
        "forecast_loss_reduction": baseline_loss - forecast_loss,
        "mean_conditional_kl": mean_kl,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    seed = 42
    bins = 10
    clean, _ = deduplicate(read_messages(args.dataset))
    splits = stratified_split(clean, seed)
    train = [tokenize(message.text) for message in splits["train"]]
    test = [tokenize(message.text) for message in splits["test"]]
    y_train = [message.label for message in splits["train"]]
    y_test = [message.label for message in splits["test"]]
    vocabulary = fit_vocabulary(train)

    bernoulli = NaiveBayes(vocabulary, "bernoulli").fit(train, y_train)
    multinomial = NaiveBayes(vocabulary, "multinomial", "map", alpha=2).fit(train, y_train)
    logistic = LogisticRegression(learning_rate=1, epochs=20, l2=0.001, batch_size=128, seed=seed)
    logistic.fit(count_matrix(train, vocabulary), y_train)

    forecasts = {
        "Class-prior baseline": prior_baseline(y_train, len(test)),
        "Bernoulli NB": [bernoulli.predict_proba(document)[1] for document in test],
        "Multinomial MAP": [multinomial.predict_proba(document)[1] for document in test],
        "Logistic regression": logistic.predict_proba(count_matrix(test, vocabulary)),
    }
    baseline_loss = binary_log_loss(y_test, forecasts["Class-prior baseline"])
    results = {}
    for name, probabilities in forecasts.items():
        result = classification_metrics(y_test, probabilities)
        loss = binary_log_loss(y_test, probabilities)
        result["cross_entropy"] = loss if np.isfinite(loss) else "infinity"
        result["brier_score"] = brier_score(y_test, probabilities)
        result["ece"] = expected_calibration_error(y_test, probabilities, bins)
        result["loss_reduction_vs_baseline"] = baseline_loss - loss if np.isfinite(loss) else "-infinity"
        results[name] = result
        print(f"{name}: accuracy {result['accuracy']:.2%}, F1 {result['f1']:.4f}, BCE {loss:.4f}")

    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": seed,
        "test_size": len(test),
        "ece_bins": bins,
        "training_spam_prior": float(np.mean(y_train)),
        "models": results,
        "known_distribution_example": known_distribution_example(),
    }
    path = args.output / "tables/04_evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
