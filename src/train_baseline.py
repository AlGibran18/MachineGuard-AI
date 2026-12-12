"""Train the first AI4I classifiers and report validation metrics as JSON."""

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline

from src.dataset import load_dataset
from src.preprocessing import DEFAULT_RANDOM_STATE, build_preprocessor, split_dataset


DEFAULT_DATA_PATH = Path("data/raw/ai4i2020.csv")
DECISION_THRESHOLD = 0.50


def evaluate_predictions(
    y_true: pd.Series, failure_probabilities: np.ndarray, *, threshold: float = DECISION_THRESHOLD
) -> dict[str, float | int]:
    """Measure ranking with probabilities and classification at the given threshold."""
    predicted = failure_probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, failure_probabilities)),
        "roc_auc": float(roc_auc_score(y_true, failure_probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def build_logistic_baseline(*, class_weight: Literal["balanced"] | None = None) -> Pipeline:
    """Return the unfitted Logistic Regression baseline with its preprocessing."""
    return make_pipeline(
        build_preprocessor(),
        LogisticRegression(solver="lbfgs", class_weight=class_weight, max_iter=1000),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data, random_state=DEFAULT_RANDOM_STATE)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train, validation = splits.train, splits.validation
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": build_logistic_baseline(),
    }

    results = {}
    for name, model in models.items():
        model.fit(train.X, train.y)
        failure_probabilities = model.predict_proba(validation.X)[:, 1]
        results[name] = evaluate_predictions(validation.y, failure_probabilities)

    report = {
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "decision_threshold": DECISION_THRESHOLD,
        "training_observations": len(train.y),
        "training_failures": int(train.y.sum()),
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "models": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
