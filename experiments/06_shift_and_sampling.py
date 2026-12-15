"""Simulate label shift, compare loss estimators, and check model mixture moments."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sms_spam.calibration import fit_temperature
from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.decision import cost_threshold, empirical_cost
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.logistic import LogisticRegression, binary_cross_entropy, sigmoid
from sms_spam.metrics import brier_score, expected_calibration_error
from sms_spam.naive_bayes import NaiveBayes
from sms_spam.sampling import importance_estimate, importance_weights, mixture_moments, sample_class_indices
from sms_spam.shift import correct_logits

ROOT = Path(__file__).resolve().parents[1]


def label_shift_experiment(labels, source_logits, source_prior, rng):
    results = []
    for target_prior in (0.05, source_prior, 0.30, 0.50):
        indices = sample_class_indices(labels, target_prior, 10000, rng)
        sampled_labels = labels[indices]
        original = source_logits[indices]
        corrected = correct_logits(original, source_prior, target_prior)
        result = {
            "target_prior": target_prior,
            "sample_spam_fraction": float(sampled_labels.mean()),
            "sample_size": len(indices),
        }
        for name, logits in (("original", original), ("corrected", corrected)):
            probabilities = sigmoid(logits)
            result[name] = {
                "log_loss": binary_cross_entropy(logits, sampled_labels),
                "brier_score": brier_score(sampled_labels, probabilities),
                "ece": expected_calibration_error(sampled_labels, probabilities),
                "decision_cost": empirical_cost(sampled_labels, probabilities, cost_threshold(10, 2), 10, 2),
            }
        results.append(result)
    return results


def estimate_summary(estimates, target_mean):
    return {
        "mean": float(estimates.mean()),
        "bias": float(estimates.mean() - target_mean),
        "variance": float(estimates.var(ddof=1)),
        "rmse": float(np.sqrt(np.mean((estimates - target_mean) ** 2))),
    }


def importance_sampling_experiment(labels, logits, rng):
    # Hold the forecasting rule fixed for every target and proposal draw.
    losses = np.logaddexp(0.0, np.where(labels == 1, -logits, logits))
    target = np.array([0.5, 0.5])
    class_means = np.array([losses[labels == label].mean() for label in (0, 1)])
    target_mean = float(target @ class_means)
    repetitions = 1000
    results = []
    for spam_prior in (0.50, 0.10, 0.02):
        proposal = np.array([1 - spam_prior, spam_prior])
        weights = importance_weights(target, proposal)
        for sample_size in (100, 1000):
            indices = sample_class_indices(labels, spam_prior, (repetitions, sample_size), rng)
            sampled_losses = losses[indices]
            raw = sampled_losses.mean(axis=1)
            weighted = importance_estimate(sampled_losses, labels[indices], weights)
            results.append({
                "proposal_spam_prior": spam_prior,
                "sample_size": sample_size,
                "weights_ham_spam": weights.tolist(),
                "theoretical_raw_bias": float(proposal @ class_means - target_mean),
                "raw": estimate_summary(raw, target_mean),
                "weighted": estimate_summary(weighted, target_mean),
            })

    # A proposal that samples ham only can recover only the covered contribution.
    toy_losses = np.array([1.0, 3.0])
    try:
        importance_weights(target, [1.0, 0.0])
    except ValueError as error:
        support_failure = str(error)
    else:
        raise AssertionError("The missing-support example should be rejected")
    return {
        "target_spam_prior": float(target[1]),
        "target_mean_log_loss": target_mean,
        "class_mean_log_losses": class_means.tolist(),
        "repetitions_per_setting": repetitions,
        "runs": results,
        "missing_support_example": {
            "proposal": [1.0, 0.0],
            "class_losses": toy_losses.tolist(),
            "exact_target_mean": float(target @ toy_losses),
            "covered_contribution": float(target[0] * toy_losses[0]),
            "error": support_failure,
        },
    }


def ensemble_experiment(train, labels, vocabulary, document, logistic_probability, rng):
    bernoulli = NaiveBayes(vocabulary, "bernoulli").fit(train, labels)
    multinomial = NaiveBayes(vocabulary, "multinomial", "map", alpha=2).fit(train, labels)
    predictions = {
        "Bernoulli NB": float(bernoulli.predict_proba(document)[1]),
        "Multinomial MAP": float(multinomial.predict_proba(document)[1]),
        "Temperature-scaled logistic regression": float(logistic_probability),
    }
    probabilities = np.array(list(predictions.values()))
    draws = 100000
    selected = rng.integers(len(probabilities), size=draws)
    outcomes = rng.random(draws) < probabilities[selected]
    return {
        "spam_probabilities_by_model": predictions,
        "theory": mixture_moments(probabilities),
        "draws": draws,
        "simulated_mean": float(outcomes.mean()),
        "simulated_variance": float(outcomes.var()),
    }


def save_plot(path, shift_rows, sampling_rows):
    figure, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    priors = [row["target_prior"] for row in shift_rows]
    for name in ("original", "corrected"):
        axes[0].plot(priors, [row[name]["log_loss"] for row in shift_rows], marker="o", label=name)
    axes[0].set(xlabel="Target spam prevalence", ylabel="Log loss", title="Label-shift correction")
    axes[0].legend()

    for prior in (0.50, 0.10, 0.02):
        rows = [row for row in sampling_rows if row["proposal_spam_prior"] == prior]
        axes[1].plot([row["sample_size"] for row in rows], [row["weighted"]["rmse"] for row in rows],
                     marker="o", label=f"Proposal spam {prior:.0%}")
    axes[1].set(xscale="log", xlabel="Samples per trial", ylabel="Weighted estimator RMSE",
                title="Importance-sampling error")
    axes[1].legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    seed = 42
    clean, _ = deduplicate(read_messages(args.dataset))
    splits = stratified_split(clean, seed)
    train = [tokenize(message.text) for message in splits["train"]]
    validation = [tokenize(message.text) for message in splits["validation"]]
    test = [tokenize(message.text) for message in splits["test"]]
    y_train = [message.label for message in splits["train"]]
    y_validation = [message.label for message in splits["validation"]]
    y_test = np.array([message.label for message in splits["test"]])
    vocabulary = fit_vocabulary(train)

    model = LogisticRegression(learning_rate=1, epochs=20, l2=0.001, batch_size=128, seed=seed)
    model.fit(count_matrix(train, vocabulary), y_train)
    validation_logits = model.decision_function(count_matrix(validation, vocabulary))
    temperature = fit_temperature(validation_logits, y_validation)
    source_logits = model.decision_function(count_matrix(test, vocabulary)) / temperature
    source_prior = float(np.mean(y_train))

    rng = np.random.default_rng(seed)
    shift = label_shift_experiment(y_test, source_logits, source_prior, rng)
    sampling = importance_sampling_experiment(y_test, source_logits, rng)
    # A fixed and ambiguous validation message makes the ensemble example readable.
    index = int(np.argmin(np.abs(validation_logits)))
    ensemble = ensemble_experiment(
        train, y_train, vocabulary, validation[index], sigmoid(validation_logits[index] / temperature), rng
    )
    ensemble["validation_message_id"] = int(splits["validation"][index].id)
    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": seed,
        "source_spam_prior": source_prior,
        "source_temperature": temperature,
        "test_pool_size": len(test),
        "label_shift": shift,
        "importance_sampling": sampling,
        "ensemble": ensemble,
    }
    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    path = tables / "06_shift_and_sampling.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plot(figures / "06_shift_and_sampling.png", shift, sampling["runs"])
    for row in shift:
        before, after = row["original"]["log_loss"], row["corrected"]["log_loss"]
        print(f"Target spam {row['target_prior']:.1%}: log loss {before:.4f} -> {after:.4f}")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
