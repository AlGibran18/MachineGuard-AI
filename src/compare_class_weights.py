"""Compare unweighted and balanced Logistic Regression on the same AI4I splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.dataset import load_dataset
from src.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.train_baseline import (
    DECISION_THRESHOLD,
    DEFAULT_DATA_PATH,
    build_logistic_baseline,
    evaluate_predictions,
)


CV_FOLDS = 5
FALSE_POSITIVE_BUDGET = 20


def threshold_within_false_positive_budget(
    y_true: pd.Series, probabilities: np.ndarray, *, budget: int
) -> float:
    """Maximize detected failures, then prefer fewer false positives and a higher threshold."""
    if budget < 0:
        raise ValueError("The false-positive budget must be nonnegative.")

    false_positive_rates, true_positive_rates, thresholds = roc_curve(
        y_true, probabilities, drop_intermediate=False
    )
    positives = int(y_true.sum())
    false_positives = np.rint(false_positive_rates * (len(y_true) - positives)).astype(int)
    true_positives = np.rint(true_positive_rates * positives).astype(int)
    eligible = np.flatnonzero(false_positives <= budget)
    best = max(eligible, key=lambda i: (true_positives[i], -false_positives[i], thresholds[i]))
    threshold = thresholds[best]
    if np.isinf(threshold):
        # Keep the no-alert scenario representable in JSON.
        threshold = np.nextafter(probabilities.max(), np.inf)
    return float(threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train, validation = splits.train, splits.validation
    if train.y.value_counts().min() < CV_FOLDS:
        parser.error(f"Each class needs at least {CV_FOLDS} training observations for cross-validation.")

    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    folds = list(splitter.split(train.X, train.y))
    results = {}
    for name, class_weight in (("unweighted", None), ("balanced", "balanced")):
        model = build_logistic_baseline(class_weight=class_weight)
        scores = cross_val_score(
            model, train.X, train.y, scoring="average_precision", cv=folds, error_score="raise"
        )

        model.fit(train.X, train.y)
        probabilities = model.predict_proba(validation.X)[:, 1]
        budget_threshold = threshold_within_false_positive_budget(
            validation.y, probabilities, budget=FALSE_POSITIVE_BUDGET
        )
        results[name] = {
            "class_weight": class_weight,
            "training_cv_average_precision": {
                "fold_scores": scores.tolist(),
                "mean": float(scores.mean()),
                "standard_deviation": float(scores.std()),
            },
            "validation": {
                label: {
                    "threshold": threshold,
                    **evaluate_predictions(validation.y, probabilities, threshold=threshold),
                }
                for label, threshold in (
                    ("reference", DECISION_THRESHOLD),
                    ("within_false_positive_budget", budget_threshold),
                )
            },
        }

    report = {
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "training_observations": len(train.y),
        "training_failures": int(train.y.sum()),
        "cross_validation_folds": CV_FOLDS,
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "false_positive_budget": FALSE_POSITIVE_BUDGET,
        "models": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
