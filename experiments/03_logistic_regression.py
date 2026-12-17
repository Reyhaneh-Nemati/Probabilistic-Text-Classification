"""Compare logistic regression optimizers and learning rates on SMS."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sms_spam.data import deduplicate, read_messages, stratified_split
from sms_spam.features import count_matrix, fit_vocabulary, tokenize
from sms_spam.logistic import (
    LogisticRegression, binary_cross_entropy, finite_difference_gradient, gradient, hessian,
)

ROOT = Path(__file__).resolve().parents[1]


def derivative_check(l2):
    features = np.array([[1., 0.], [0., 2.], [1., 1.]])
    labels = np.array([0, 1, 1])
    weights = np.array([0.3, -0.2])
    bias = 0.1
    dw, db = gradient(features, labels, weights, bias, l2)
    analytic = np.append(dw, db)
    numerical = finite_difference_gradient(features, labels, weights, bias, l2)
    curvature = hessian(features, weights, bias, l2)
    return {
        "analytic_gradient": analytic.tolist(),
        "numeric_gradient": numerical.tolist(),
        "max_absolute_error": float(np.max(np.abs(analytic - numerical))),
        "hessian": curvature.tolist(),
        "hessian_eigenvalues": np.linalg.eigvalsh(curvature).tolist(),
    }


def save_loss_plot(path, runs):
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for (optimizer, rate, result) in runs:
        axis = axes[0] if optimizer == "Batch GD" else axes[1]
        axis.plot(result["train_objective"], label=f"rate {rate:g}")
    for axis, title in zip(axes, ("Batch GD", "Mini-batch SGD")):
        axis.set(title=title, xlabel="Epoch", ylabel="Training objective (BCE + L2)")
        axis.legend()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/SMSSpamCollection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.l2) or args.l2 < 0:
        parser.error("Use positive epochs and batch size and finite nonnegative L2")
    if any(not np.isfinite(rate) or rate <= 0 for rate in args.rates):
        parser.error("Learning rates must be positive and finite")

    clean, _ = deduplicate(read_messages(args.dataset))
    splits = stratified_split(clean, args.seed)
    train = [tokenize(message.text) for message in splits["train"]]
    validation = [tokenize(message.text) for message in splits["validation"]]
    vocabulary = fit_vocabulary(train)
    x_train = count_matrix(train, vocabulary)
    x_val = count_matrix(validation, vocabulary)
    y_train = np.array([message.label for message in splits["train"]])
    y_val = np.array([message.label for message in splits["validation"]])

    runs = []
    for optimizer, batch_size in (("Batch GD", None), ("Mini-batch SGD", args.batch_size)):
        for rate in args.rates:
            model = LogisticRegression(rate, args.epochs, args.l2, batch_size, args.seed)
            model.fit(x_train, y_train)
            logits = model.decision_function(x_val)
            result = {
                "optimizer": optimizer,
                "learning_rate": rate,
                "train_objective": model.losses,
                "validation_log_loss": binary_cross_entropy(logits, y_val),
                "validation_accuracy": float(np.mean((logits > 0) == y_val)),
            }
            runs.append((optimizer, rate, result))
            print(f"{optimizer}, rate {rate:g}: validation loss {result['validation_log_loss']:.4f}, "
                  f"accuracy {result['validation_accuracy']:.2%}")

    summary = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "seed": args.seed,
        "epochs": args.epochs,
        "l2": args.l2,
        "mini_batch_size": args.batch_size,
        "train_shape": list(x_train.shape),
        "validation_shape": list(x_val.shape),
        "derivative_check": derivative_check(args.l2),
        "runs": [result for _, _, result in runs],
    }
    tables, figures = args.output / "tables", args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / "03_logistic_regression.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_loss_plot(figures / "03_learning_curves.png", runs)


if __name__ == "__main__":
    main()
