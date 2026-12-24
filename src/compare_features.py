"""Measure physical features for XGBoost on training folds and validation, without scoring the test split."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from os import cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline

from src.data.validation import DEFAULT_DATA_PATH, load_dataset
from src.features.physics import (
    PHYSICAL_FEATURES, POWER, STRAIN, TEMPERATURE_DIFFERENCE, build_physical_preprocessor, documented_failure_rules,
)
from src.features.preprocessing import DEFAULT_RANDOM_STATE, DataPartition, split_dataset
from src.models.boosting import build_classifier, build_raw_xgboost
from src.models.evaluation import (
    CV_FOLDS, FALSE_POSITIVE_BUDGET, evaluate_predictions, threshold_within_false_positive_budget,
)


CV_REPEATS = 5
STRICTER_BUDGETS = (0, 5, 10, 14)
FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF")
VARIANTS = {
    "raw": (),
    "raw_and_power": (POWER,),
    "raw_and_temperature_difference": (TEMPERATURE_DIFFERENCE,),
    "raw_and_strain": (STRAIN,),
    "raw_and_all_physical": PHYSICAL_FEATURES,
}


def build_variant(name: str) -> Pipeline:
    """Keep the fixed XGBoost configuration and change only the inputs."""
    features = VARIANTS[name]
    return make_pipeline(build_physical_preprocessor(features), build_classifier()) if features else build_raw_xgboost()


def failures_by_mode(modes: pd.DataFrame, labels: pd.Series, alerts: np.ndarray) -> dict[str, dict[str, int]]:
    """Count detections per recorded failure mode. One failure can have several modes."""
    failed = labels.eq(1)
    groups = {mode: failed & modes[mode].eq(1) for mode in FAILURE_MODES}
    groups["no_listed_mode"] = failed & modes[list(FAILURE_MODES)].sum(axis=1).eq(0)
    return {name: {"failures": int(rows.sum()), "detected": int((rows & alerts).sum())} for name, rows in groups.items()}


def evaluate_variant(name: str, train: DataPartition, validation: DataPartition, modes: pd.DataFrame) -> dict[str, object]:
    model = build_variant(name)
    repeated = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=DEFAULT_RANDOM_STATE)
    scores = []
    for fitted_rows, scored_rows in repeated.split(train.X, train.y):
        fold = clone(model).fit(train.X.iloc[fitted_rows], train.y.iloc[fitted_rows])
        scores.append(float(average_precision_score(
            train.y.iloc[scored_rows], fold.predict_proba(train.X.iloc[scored_rows])[:, 1]
        )))

    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    out_of_fold = cross_val_predict(clone(model), train.X, train.y, cv=folds, method="predict_proba")[:, 1]
    model.fit(train.X, train.y)
    probabilities = model.predict_proba(validation.X)[:, 1]
    threshold = threshold_within_false_positive_budget(validation.y, probabilities, budget=FALSE_POSITIVE_BUDGET)
    return {
        "training_cv_average_precision": {
            "fold_scores": scores, "mean": float(np.mean(scores)), "standard_deviation": float(np.std(scores)),
        },
        "validation": {
            "threshold": threshold,
            **evaluate_predictions(validation.y, probabilities, threshold=threshold),
            "brier_score": float(brier_score_loss(validation.y, probabilities)),
            "failure_modes": failures_by_mode(modes.loc[validation.X.index], validation.y, probabilities >= threshold),
            "detected_within_stricter_budgets": {
                str(budget): int((probabilities[validation.y.eq(1)] >= threshold_within_false_positive_budget(
                    validation.y, probabilities, budget=budget
                )).sum())
                for budget in STRICTER_BUDGETS
            },
        },
        "training_out_of_fold": {
            **evaluate_predictions(train.y, out_of_fold, threshold=threshold),
            "brier_score": float(brier_score_loss(train.y, out_of_fold)),
            "failure_modes": failures_by_mode(modes.loc[train.X.index], train.y, out_of_fold >= threshold),
        },
    }


def rule_report(partition: DataPartition, modes: pd.DataFrame) -> dict[str, object]:
    alerts = documented_failure_rules(partition.X).to_numpy()
    failed = partition.y.eq(1).to_numpy()
    return {
        "true_positives": int((alerts & failed).sum()),
        "false_positives": int((alerts & ~failed).sum()),
        "false_negatives": int((~alerts & failed).sum()),
        "failure_modes": failures_by_mode(modes.loc[partition.X.index], partition.y, alerts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()
    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    train, validation, modes = splits.train, splits.validation, data[list(FAILURE_MODES)]
    with ProcessPoolExecutor(min(len(VARIANTS), cpu_count() or 1)) as executor:
        jobs = {name: executor.submit(evaluate_variant, name, train, validation, modes) for name in VARIANTS}
        results = {name: job.result() for name, job in jobs.items()}
    raw_scores = results["raw"]["training_cv_average_precision"]["fold_scores"]
    for result in results.values():
        scores = result["training_cv_average_precision"]
        scores["folds_above_raw"] = sum(score > raw for score, raw in zip(scores["fold_scores"], raw_scores, strict=True))

    print(json.dumps({
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "cross_validation": {"folds": CV_FOLDS, "repeats": CV_REPEATS},
        "false_positive_budget": FALSE_POSITIVE_BUDGET,
        "test_split_scored": False,
        "variants": results,
        "documented_rules": {
            "training": rule_report(train, modes), "validation": rule_report(validation, modes),
        },
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
