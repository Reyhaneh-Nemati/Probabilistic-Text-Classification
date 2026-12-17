"""Compare SMS classifiers with paired intervals and exact McNemar tests."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.inference import align_predictions, bonferroni, bootstrap_intervals, mcnemar, mcnemar_power, paired_clt_interval
from sms_spam.logistic import LogisticRegression
from sms_spam.metrics import classification_metrics
from sms_spam.naive_bayes import NaiveBayes

ROOT = Path(__file__).resolve().parents[1]
COMPARISONS = [
    ("Logistic regression", "Multinomial MAP"),
    ("Logistic regression", "Bernoulli NB"),
    ("Multinomial MAP", "Bernoulli NB"),
]


def shares_template(first, second):
    return min(len(first), len(second)) >= 4 and len(first & second) / len(first | second) >= 0.8


def template_groups(documents):
    """Group similar test messages by connected components of token-set overlap."""
    token_sets = [set(document) for document in documents]
    groups = np.arange(len(documents))
    matches = 0
    for i, first in enumerate(token_sets):
        if len(first) < 4:
            continue
        for j in range(i):
            second = token_sets[j]
            if shares_template(first, second):
                matches += 1
                groups[groups == groups[j]] = groups[i]
    return groups, matches


def template_matches(test, development):
    """Find test rows with a near-duplicate in a development partition."""
    pool = [set(document) for document in development]
    word_index = defaultdict(set)
    for index, words in enumerate(pool):
        if len(words) >= 4:
            for word in words:
                word_index[word].add(index)
    matching = []
    for document in test:
        words = set(document)
        candidates = set()
        if len(words) >= 4:
            for word in words:
                candidates.update(word_index.get(word, ()))
        matching.append(any(shares_template(words, pool[index]) for index in candidates))
    return np.array(matching)


def save_plot(path, rows):
    figure, axis = plt.subplots(figsize=(9, 3.5), layout="constrained")
    for index, row in enumerate(rows):
        lower, upper = row["paired_bootstrap"]["accuracy_interval"]
        axis.hlines(index, 100 * lower, 100 * upper, color="tab:blue")
        axis.plot(100 * row["accuracy_clt"]["difference"], index, "o", color="tab:blue")
    axis.axvline(0, color="gray", linestyle="--")
    axis.set_yticks(range(len(rows)), [f"{row['first']} vs {row['second']}" for row in rows])
    axis.invert_yaxis()
    axis.set(xlabel="Accuracy difference (percentage points)", title="Paired differences with 95% bootstrap intervals")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    seed = 42
    repetitions = 10000
    family_alpha = 0.05
    alpha = family_alpha / len(COMPARISONS)
    alternative = 0.75
    raw = read_messages(args.dataset)
    clean, _ = deduplicate(raw)
    splits = stratified_split(clean, seed)
    train = [tokenize(message.text) for message in splits["train"]]
    validation = [tokenize(message.text) for message in splits["validation"]]
    y_train = [message.label for message in splits["train"]]
    test_messages = sorted(splits["test"], key=lambda message: message.id)
    test = [tokenize(message.text) for message in test_messages]
    ids = [message.id for message in test_messages]
    labels = {message.id: message.label for message in test_messages}
    vocabulary = fit_vocabulary(train)

    logistic = LogisticRegression(learning_rate=1, epochs=20, l2=0.001, batch_size=128, seed=seed)
    logistic.fit(count_matrix(train, vocabulary), y_train)
    bernoulli = NaiveBayes(vocabulary, "bernoulli").fit(train, y_train)
    multinomial = NaiveBayes(vocabulary, "multinomial", "map", alpha=2).fit(train, y_train)
    decisions = {
        "Logistic regression": logistic.decision_function(count_matrix(test, vocabulary)) > 0,
        "Multinomial MAP": [multinomial.predict_proba(document)[1] > 0.5 for document in test],
        "Bernoulli NB": [bernoulli.predict_proba(document)[1] > 0.5 for document in test],
    }
    predictions = {name: dict(zip(ids, values)) for name, values in decisions.items()}
    groups, matches = template_groups(test)
    matches_training = template_matches(test, train)
    matches_validation = template_matches(test, validation)
    unmatched = ~(matches_training | matches_validation)
    _, group_sizes = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    rows = []
    for first_name, second_name in COMPARISONS:
        truth, first, second = align_predictions(labels, predictions[first_name], predictions[second_name])
        first_correct = first == truth
        second_correct = second == truth
        difference = first_correct.astype(int) - second_correct.astype(int)
        exact = mcnemar(first_correct, second_correct)
        discordant = exact["first_only_correct"] + exact["second_only_correct"]
        correction = bonferroni(exact["p_value"], len(COMPARISONS), family_alpha)
        adjusted = correction["adjusted_p_value"]
        first_metrics = classification_metrics(truth, first)
        second_metrics = classification_metrics(truth, second)
        rows.append({
            "first": first_name,
            "second": second_name,
            "first_metrics": first_metrics,
            "second_metrics": second_metrics,
            "accuracy_clt": paired_clt_interval(difference),
            "accuracy_difference_without_development_template_matches":
                float(difference[unmatched].mean()) if unmatched.any() else None,
            "f1_difference": first_metrics["f1"] - second_metrics["f1"],
            "paired_bootstrap": bootstrap_intervals(truth, first, second, rng, repetitions),
            "group_bootstrap": bootstrap_intervals(truth, first, second, rng, repetitions, groups=groups),
            "mcnemar": exact,
            "bonferroni_p_value": adjusted,
            "reject_after_bonferroni": correction["reject"],
            "power_at_observed_discordances": mcnemar_power(discordant, alpha, alternative),
        })
        print(f"{first_name} vs {second_name}: accuracy difference {difference.mean():+.2%}, "
              f"Bonferroni p={adjusted:.4f}")

    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": seed,
        "test_size": len(test),
        "bootstrap_repetitions": repetitions,
        "family_alpha": family_alpha,
        "per_test_alpha": alpha,
        "power_alternative_probability_first_only_given_disagreement": alternative,
        "dependence_audit": {
            "exact_normalized_duplicates_in_test": len(test_messages) - len({m.text for m in test_messages}),
            "near_duplicate_pairs": matches,
            "test_groups": len(group_sizes),
            "groups_with_multiple_messages": int(np.sum(group_sizes > 1)),
            "largest_group": int(group_sizes.max()),
            "test_messages_matching_training_templates": int(matches_training.sum()),
            "test_messages_matching_validation_templates": int(matches_validation.sum()),
            "test_messages_without_development_template_matches": int(unmatched.sum()),
        },
        "comparisons": rows,
    }
    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    path = tables / "07_paired_validation.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plot(figures / "07_paired_accuracy.png", rows)
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
