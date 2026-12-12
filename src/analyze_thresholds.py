"""Compare Logistic Regression decision thresholds on the AI4I validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

from src.data.validation import DEFAULT_DATA_PATH, load_dataset
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.models.evaluation import DECISION_THRESHOLD, evaluate_predictions
from src.models.logistic import build_logistic_baseline


def select_thresholds(
    precision: np.ndarray, recall: np.ndarray, thresholds: np.ndarray
) -> dict[str, float]:
    """Select operating points from the precision-recall curve."""
    # The final precision-recall point has no corresponding threshold.
    candidates = pd.DataFrame(
        {"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1]}
    )
    precision_plus_recall = candidates["precision"] + candidates["recall"]
    candidates["f1"] = (
        (2 * candidates["precision"] * candidates["recall"]).div(precision_plus_recall).fillna(0)
    )
    by_f1 = candidates.sort_values(["f1", "precision", "threshold"], ascending=False)
    by_precision = candidates.sort_values(["precision", "recall", "threshold"], ascending=False)

    selected = {
        "Reference": DECISION_THRESHOLD,
        "Max F1": float(by_f1.iloc[0]["threshold"]),
    }
    for minimum_recall in (0.50, 0.70):
        eligible = by_precision.loc[by_precision["recall"] >= minimum_recall]
        selected[f"Recall >= {minimum_recall:.0%}"] = float(eligible.iloc[0]["threshold"])
    return selected


def save_plot(
    path: Path,
    precision: np.ndarray,
    recall: np.ndarray,
    results: dict[str, dict[str, float | int]],
    prevalence: float,
) -> None:
    """Render the precision-recall curve and alert counts for the selected thresholds."""
    fig = Figure(figsize=(11.4, 5), layout="constrained")
    curve_ax, counts_ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.15]})
    curve_ax.step(recall, precision, color="#276678", linewidth=1.8, where="post")
    curve_ax.axhline(
        prevalence, color="#66757a", linestyle="--", label=f"Class share ({prevalence:.1%})"
    )

    markers = ["o", "D", "s", "^"]
    for (label, result), marker in zip(results.items(), markers, strict=True):
        curve_ax.scatter(
            result["recall"], result["precision"], marker=marker, s=60,
            color="#a84d25", edgecolor="white", zorder=3,
            label=f"{label} ({result['threshold']:.4f})",
        )
    curve_ax.set(
        title="Precision–recall curve", xlabel="Recall", ylabel="Precision",
        xlim=(0, 1), ylim=(0, 1.03),
    )
    curve_ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    curve_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    curve_ax.legend(loc="upper right", fontsize=8)

    offsets = np.arange(len(results))
    width = 0.23
    count_series = (
        ("true_positives", "Detected failures", "#276678", -width),
        ("false_negatives", "Missed failures", "#e39d43", 0),
        ("false_positives", "False alarms", "#a84d25", width),
    )
    for metric, label, color, shift in count_series:
        bars = counts_ax.bar(
            offsets + shift, [result[metric] for result in results.values()],
            width=width, label=label, color=color,
        )
        counts_ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
    counts_ax.set_xticks(offsets, results.keys(), fontsize=9)
    counts_ax.set(title="Outcomes at selected thresholds", ylabel="Validation observations")
    counts_ax.margins(y=0.22)
    counts_ax.legend(loc="upper left", fontsize=8)

    for ax in (curve_ax, counts_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e2e6", alpha=0.7)
    fig.suptitle("Logistic Regression on the AI4I 2020 validation split", fontsize=14)
    fig.savefig(path, dpi=150, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    parser.add_argument("--plot", type=Path, help="Save the chart to this image path")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train, validation = splits.train, splits.validation
    model = build_logistic_baseline().fit(train.X, train.y)
    probabilities = model.predict_proba(validation.X)[:, 1]
    precision, recall, thresholds = precision_recall_curve(validation.y, probabilities)
    choices = select_thresholds(precision, recall, thresholds)
    results = {
        label: {
            "threshold": threshold,
            **evaluate_predictions(validation.y, probabilities, threshold=threshold),
        }
        for label, threshold in choices.items()
    }
    prevalence = float(validation.y.mean())
    if args.plot is not None:
        save_plot(args.plot, precision, recall, results, prevalence)
    report = {
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "thresholds": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
