"""Calibrate SMS spam probabilities and compare decision costs."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sms_spam.calibration import fit_temperature, temperature_probabilities
from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.decision import cost_threshold, empirical_cost
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.logistic import LogisticRegression, binary_cross_entropy
from sms_spam.metrics import brier_score, expected_calibration_error, reliability_bins

ROOT = Path(__file__).resolve().parents[1]


def save_plots(figures, metrics, costs, bayes_threshold):
    figure, axis = plt.subplots(layout="constrained")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name, result in metrics.items():
        rows = result["reliability_bins"]
        axis.plot([row["mean_probability"] for row in rows],
                  [row["spam_rate"] for row in rows], marker="o", label=name)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted spam probability",
             ylabel="Observed spam fraction", title="Test reliability diagram")
    axis.legend()
    figure.savefig(figures / "05_reliability.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(layout="constrained")
    for name, rows in costs.items():
        axis.plot([row["threshold"] for row in rows], [row["mean"] for row in rows], label=name)
    axis.axvline(0.5, linestyle="--", color="gray", label="0.5")
    axis.axvline(bayes_threshold, linestyle=":", color="black", label="Bayes threshold (5/6)")
    axis.set(xlabel="Spam decision threshold", ylabel="Mean cost per message", title="Test decision cost")
    axis.legend()
    figure.savefig(figures / "05_threshold_cost.png", dpi=150)
    plt.close(figure)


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
    validation = [tokenize(message.text) for message in splits["validation"]]
    test = [tokenize(message.text) for message in splits["test"]]
    y_train = [message.label for message in splits["train"]]
    y_validation = [message.label for message in splits["validation"]]
    y_test = [message.label for message in splits["test"]]
    vocabulary = fit_vocabulary(train)

    model = LogisticRegression(learning_rate=1, epochs=20, l2=0.001, batch_size=128, seed=seed)
    model.fit(count_matrix(train, vocabulary), y_train)
    validation_logits = model.decision_function(count_matrix(validation, vocabulary))
    temperature = fit_temperature(validation_logits, y_validation)
    test_logits = model.decision_function(count_matrix(test, vocabulary))

    fp_cost, fn_cost = 10, 2
    bayes_threshold = cost_threshold(fp_cost, fn_cost)
    thresholds = sorted(set(np.linspace(0, 1, 101)) | {bayes_threshold})
    metrics, costs = {}, {}
    for name, scale in (("Uncalibrated", 1.0), ("Temperature scaled", temperature)):
        probabilities = temperature_probabilities(test_logits, scale)
        metrics[name] = {
            "log_loss": binary_cross_entropy(test_logits / scale, y_test),
            "brier_score": brier_score(y_test, probabilities),
            "ece": expected_calibration_error(y_test, probabilities, bins),
            "reliability_bins": reliability_bins(y_test, probabilities, bins),
        }
        costs[name] = []
        for threshold in thresholds:
            result = empirical_cost(y_test, probabilities, threshold, fp_cost, fn_cost)
            costs[name].append({"threshold": float(threshold), **result})
        print(f"{name}: test log loss {metrics[name]['log_loss']:.4f}, ECE {metrics[name]['ece']:.4f}")

    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": seed,
        "validation_size": len(validation),
        "test_size": len(test),
        "ece_bins": bins,
        "temperature": temperature,
        "validation_log_loss_before": binary_cross_entropy(validation_logits, y_validation),
        "validation_log_loss_after": binary_cross_entropy(validation_logits / temperature, y_validation),
        "false_positive_cost": fp_cost,
        "false_negative_cost": fn_cost,
        "bayes_threshold": bayes_threshold,
        "test_metrics": metrics,
        "test_cost_curve": costs,
    }
    tables = args.output / "tables"
    figures = args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    path = tables / "05_calibration_and_cost.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plots(figures, metrics, costs, bayes_threshold)
    print(f"Fitted temperature: {temperature:.4f}. Bayes threshold: {bayes_threshold:.4f}.")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
