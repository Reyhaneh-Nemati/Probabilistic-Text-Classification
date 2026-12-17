"""Generate train-only statistics, split metadata, and Section 01 plots."""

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
from sms_spam.descriptive import (
    binary_counts, conditional_probability, covariance, entropy, expectation,
    independence_check, joint_probability, marginals, mutual_information, standard_deviation, variance,
)
from sms_spam.features import fit_vocabulary, tokenize

LABELS = {0: "ham", 1: "spam"}
ROOT = Path(__file__).resolve().parents[1]


def class_counts(messages):
    counts = Counter(message.label for message in messages)
    return {name: counts[label] for label, name in LABELS.items()}


def moments(values):
    return {
        "mean": expectation(values),
        "variance": variance(values),
        "standard_deviation": standard_deviation(values),
    }


def summarize_table(x, y):
    counts = binary_counts(x, y)
    joint = joint_probability(counts)
    px, py = marginals(joint)
    conditional = conditional_probability(joint)
    reverse = conditional_probability(joint.T)
    independence = independence_check(joint)
    return {
        "counts": counts.tolist(),
        "joint": joint.tolist(),
        "marginal_x": px.tolist(),
        "marginal_y": py.tolist(),
        "p_y_given_x": [[None if np.isnan(p) else float(p) for p in row] for row in conditional],
        "p_x_given_y": [[None if np.isnan(p) else float(p) for p in row] for row in reverse],
        "joint_minus_independent": independence["difference"].tolist(),
        "independence_check": {
            "expected_joint": independence["expected_joint"].tolist(),
            "max_absolute_difference": independence["max_absolute_difference"],
            "independent_within_tolerance": independence["independent_within_tolerance"],
            "tolerance": independence["tolerance"],
        },
        "covariance": covariance(x, y),
        "mutual_information_bits": mutual_information(joint),
    }


def save_plots(figures, counts, frequencies, lengths):
    fig, axis = plt.subplots(layout="constrained")
    axis.bar(counts.keys(), counts.values())
    axis.set(title="Training class counts", ylabel="Messages")
    fig.savefig(figures / "01_class_counts.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    for (name, words), axis in zip(frequencies.items(), axes):
        labels, totals = zip(*reversed(words))
        axis.barh(labels, totals)
        axis.set(title=name, xlabel="Training token occurrences")
    fig.savefig(figures / "01_token_frequencies.png")
    plt.close(fig)

    fig, axis = plt.subplots(layout="constrained")
    bins = np.histogram_bin_edges(np.concatenate(list(lengths.values())), bins=25)
    for name, values in lengths.items():
        axis.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)),
                  histtype="step", label=name)
    axis.set(title="Training message lengths", xlabel="Tokens per message",
             ylabel="Fraction of class per bin")
    axis.legend()
    fig.savefig(figures / "01_message_lengths.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--words", nargs=2, default=["free", "win"], metavar=("ROW", "COLUMN"))
    args = parser.parse_args()

    words = []
    for word in args.words:
        parts = tokenize(word)
        if len(parts) != 1:
            parser.error("--words requires two individual tokens")
        words.append(parts[0])

    raw = read_messages(args.dataset)
    cleaned, audit = deduplicate(raw)
    splits = stratified_split(cleaned, args.seed)
    train = splits["train"]
    labels = np.array([message.label for message in train])
    documents = [tokenize(message.text) for message in train]
    vocabulary = fit_vocabulary(documents)
    tokens = [set(document) for document in documents]
    word_presence = {
        word: np.array([word in document for document in tokens])
        for word in words
    }
    x, y = (word_presence[word] for word in words)
    message_lengths = np.array([len(document) for document in documents])
    lengths, frequencies, dependence = {}, {}, {"overall": summarize_table(x, y)}
    for label, name in LABELS.items():
        mask = labels == label
        lengths[name] = message_lengths[mask]
        frequencies[name] = Counter(
            word for document, actual in zip(documents, labels)
            if actual == label for word in document
        ).most_common(15)
        dependence[name] = summarize_table(x[mask], y[mask])

    manifest = {
        "dataset": "UCI SMS Spam Collection (228)",
        "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": args.seed,
        "raw_counts": class_counts(raw),
        "cleaned_counts": class_counts(cleaned),
        "deduplication": audit,
        "splits": {
            name: {"counts": class_counts(rows), "ids": [message.id for message in rows]}
            for name, rows in splits.items()
        },
    }
    counts = class_counts(train)
    summary = {
        "class_counts": counts,
        "class_proportions": {name: count / len(train) for name, count in counts.items()},
        "vocabulary_size": len(vocabulary),
        "top_tokens": frequencies,
        "token_length_moments": {name: moments(values) for name, values in lengths.items()},
        "word_pair": {"row": words[0], "column": words[1]},
        "free_win_dependence" if words == ["free", "win"] else "word_pair_dependence": dependence,
        "class_entropy_bits": entropy(np.bincount(labels, minlength=2) / len(labels)),
        "word_vs_class": {
            word: {
                **summarize_table(present, labels),
                "word_entropy_bits": entropy(np.bincount(present.astype(int), minlength=2) / len(labels)),
            }
            for word, present in word_presence.items()
        },
    }

    split_dir = ROOT / "data/splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / f"split_seed_{args.seed}.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / "01_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_plots(figures, counts, frequencies, lengths)
    print(f"Raw messages: {len(raw)}. After deduplication: {len(cleaned)}.")
    print("Partition sizes:", {name: len(rows) for name, rows in splits.items()})
    print(f"Statistics and figures: {args.output}")


if __name__ == "__main__":
    main()
