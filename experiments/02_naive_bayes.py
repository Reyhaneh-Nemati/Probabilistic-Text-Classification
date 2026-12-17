"""Compare Naive Bayes estimators on validation messages."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.naive_bayes import NaiveBayes, dirichlet_predictive, posterior_from_log_scores

ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, documents, messages, integrated=False):
    rows = []
    correct = impossible = zero_true = 0
    log_losses = []
    for document, message in zip(documents, messages):
        scores = model.log_scores(document, integrated=integrated)
        if np.isneginf(scores).all():
            impossible += 1
            spam_probability = None
        else:
            probabilities = posterior_from_log_scores(scores)
            spam_probability = float(probabilities[1])
            correct += int(probabilities.argmax() == message.label)
            if np.isneginf(scores[message.label]):
                zero_true += 1
            else:
                # Normalize in log space before extracting the true-label loss.
                log_losses.append(float(np.logaddexp(*scores) - scores[message.label]))
        rows.append({"id": message.id, "spam_probability": spam_probability})

    covered = len(rows) - impossible
    mean_loss = None
    if covered and not zero_true:
        mean_loss = float(np.mean(log_losses))
    return {
        "scored": covered,
        "all_classes_impossible": impossible,
        "true_class_impossible_among_scored": zero_true,
        "accuracy_on_scored": correct / covered if covered else None,
        "mean_log_loss_on_scored": mean_loss,
    }, rows


def diagnostics(documents, validation, vocabulary, mle, mean):
    training_counts = Counter(word for document in documents for word in document)
    validation_counts = Counter(word for document in validation for word in document)
    rare = min(training_counts, key=lambda word: (training_counts[word], word))
    index = vocabulary[rare]
    oov = sum(count for word, count in validation_counts.items() if word not in vocabulary)
    posterior = np.array([2.0, 1.0])
    return {
        "rare_training_word": rare,
        "rare_word_training_count": training_counts[rare],
        "rare_word_mle_by_class": mle.probabilities[:, index].tolist(),
        "rare_word_posterior_mean_by_class": mean.probabilities[:, index].tolist(),
        "in_vocabulary_zero_mle_per_class": (mle.probabilities == 0).sum(axis=1).tolist(),
        "validation_token_occurrences": sum(validation_counts.values()),
        "validation_oov_token_occurrences": oov,
        "toy_repeated_token": {
            "posterior_parameters": posterior.tolist(),
            "plug_in_probability": float((posterior[0] / posterior.sum()) ** 2),
            "integrated_probability": float(np.exp(dirichlet_predictive([0, 0], posterior))),
        },
        "underflow_demo": {
            "direct_products": [0.01 ** 500, 0.02 ** 500],
            "log_scores": [float(500 * np.log(p)) for p in (0.01, 0.02)],
        },
    }


def save_figure(path, summaries, validation_size):
    names = list(summaries)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].barh(names, [summaries[name]["scored"] / validation_size for name in names])
    axes[0].set(xlim=(0, 1.05), xlabel="Fraction of validation messages scored", title="Coverage")
    # Show accuracy only when the denominator is the full validation split.
    full = [name for name in names if summaries[name]["scored"] == validation_size]
    axes[1].barh(full, [summaries[name]["accuracy_on_scored"] for name in full])
    axes[1].set(xlim=(0, 1.05), xlabel="Fraction correct", title="Accuracy at full coverage")
    fig.savefig(path)
    plt.close(fig)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare_sklearn(train, labels, validation, validation_labels, vocabulary, predictions, alpha):
    """Compare equivalent fixed-probability models on identical features."""
    import sklearn
    from sklearn.naive_bayes import BernoulliNB, MultinomialNB

    x_train = count_matrix(train, vocabulary)
    x_validation = count_matrix(validation, vocabulary)
    references = {
        "Bernoulli": BernoulliNB(alpha=1.0, binarize=0.0),
        "Multinomial MAP": MultinomialNB(alpha=alpha - 1),
        "Multinomial mean": MultinomialNB(alpha=alpha),
    }
    tolerance = 1e-10
    comparisons = {}
    for name, reference in references.items():
        reference.fit(x_train, labels)
        actual = np.array([row["spam_probability"] for row in predictions[name]])
        expected = reference.predict_proba(x_validation)[:, 1]
        actual_labels = actual > 0.5
        expected_labels = reference.predict(x_validation)
        max_error = float(np.max(np.abs(actual - expected)))
        disagreements = int(np.count_nonzero(actual_labels != expected_labels))
        comparisons[name] = {
            "sklearn_model": type(reference).__name__,
            "sklearn_alpha": reference.alpha,
            "our_accuracy": float(np.mean(actual_labels == validation_labels)),
            "sklearn_accuracy": float(np.mean(expected_labels == validation_labels)),
            "max_absolute_probability_difference": max_error,
            "label_disagreements": disagreements,
            "passed": max_error <= tolerance and disagreements == 0,
        }
    return {
        "sklearn_version": sklearn.__version__,
        "validation_size": len(validation),
        "probability_tolerance": tolerance,
        "models": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=2.0, help="Common Dirichlet parameter, greater than 1")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--compare-sklearn", action="store_true", help="Run the optional reference comparison")
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha <= 1:
        parser.error("--alpha must be finite and greater than 1 for the interior MAP comparison")

    clean, _ = deduplicate(read_messages(args.dataset))
    splits = stratified_split(clean, args.seed)
    train = [tokenize(message.text) for message in splits["train"]]
    labels = [message.label for message in splits["train"]]
    validation = [tokenize(message.text) for message in splits["validation"]]
    vocabulary = fit_vocabulary(train)

    bernoulli = NaiveBayes(vocabulary, "bernoulli").fit(train, labels)
    multinomial = {
        estimator: NaiveBayes(vocabulary, "multinomial", estimator, args.alpha).fit(train, labels)
        for estimator in ("mle", "map", "mean")
    }
    configurations = [
        ("Bernoulli", bernoulli, False),
        ("Multinomial MLE", multinomial["mle"], False),
        ("Multinomial MAP", multinomial["map"], False),
        ("Multinomial mean", multinomial["mean"], False),
        ("Multinomial integrated", multinomial["mean"], True),
    ]
    summaries, predictions = {}, {}
    for name, model, integrated in configurations:
        summaries[name], predictions[name] = evaluate(model, validation, splits["validation"], integrated)

    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": args.seed,
        "dirichlet_alpha": args.alpha,
        "bernoulli_beta_alpha": bernoulli.alpha,
        "vocabulary_size": len(vocabulary),
        "validation_size": len(validation),
        "models": summaries,
        "diagnostics": diagnostics(train, validation, vocabulary, multinomial["mle"], multinomial["mean"]),
    }
    write_json(args.output / "tables/02_naive_bayes.json", summary)
    write_json(args.output / "predictions/02_validation_probabilities.json", predictions)
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_figure(figures / "02_naive_bayes_validation.png", summaries, len(validation))
    for name, result in summaries.items():
        print(f"{name}: {result['scored']}/{len(validation)} scored, accuracy={result['accuracy_on_scored']}")
    if args.compare_sklearn:
        validation_labels = [message.label for message in splits["validation"]]
        comparison = compare_sklearn(
            train, labels, validation, validation_labels, vocabulary, predictions, args.alpha
        )
        comparison["dataset_sha256"] = summary["dataset_sha256"]
        comparison["seed"] = args.seed
        comparison["dirichlet_alpha"] = args.alpha
        path = args.output / "tables/02_sklearn_comparison.json"
        write_json(path, comparison)
        for name, result in comparison["models"].items():
            print(f"{name} vs scikit-learn: max probability difference "
                  f"{result['max_absolute_probability_difference']:.3g}, "
                  f"label disagreements {result['label_disagreements']}")
        print(f"Reference comparison saved to {path}")
        if not all(result["passed"] for result in comparison["models"].values()):
            raise SystemExit("A scikit-learn comparison exceeded the agreement criteria")


if __name__ == "__main__":
    main()
