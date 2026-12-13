"""Compare Isolation Forest and fixed XGBoost alerts on the AI4I validation split."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.anomaly.isolation_forest import (
    N_ESTIMATORS,
    QUANTILE_METHOD,
    REFERENCE_QUANTILE,
    fit_isolation_forest,
)
from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.evaluate_final import FINAL_THRESHOLD
from src.features.preprocessing import DEFAULT_RANDOM_STATE, DataPartition, split_dataset
from src.models.boosting import build_xgboost


def alert_overlap(isolation_alerts: np.ndarray, xgboost_alerts: np.ndarray) -> dict[str, int]:
    return {
        "observations": len(isolation_alerts),
        "both": int(np.count_nonzero(isolation_alerts & xgboost_alerts)),
        "isolation_forest_only": int(np.count_nonzero(isolation_alerts & ~xgboost_alerts)),
        "xgboost_only": int(np.count_nonzero(~isolation_alerts & xgboost_alerts)),
        "neither": int(np.count_nonzero(~isolation_alerts & ~xgboost_alerts)),
    }


def evaluate_anomalies(train: DataPartition, validation: DataPartition) -> dict[str, object]:
    detector = fit_isolation_forest(train)
    isolation_alerts = detector.flag(validation.X)

    model = build_xgboost().fit(train.X, train.y)
    xgboost_alerts = model.predict_proba(validation.X)[:, 1] >= FINAL_THRESHOLD
    recorded_failure = validation.y.eq(1).to_numpy()

    return {
        "training_observations": len(train.y),
        "isolation_forest": {
            "n_estimators": N_ESTIMATORS,
            "reference_observations": int(train.y.eq(0).sum()),
            "reference_quantile": REFERENCE_QUANTILE,
            "quantile_method": QUANTILE_METHOD,
            "threshold": detector.threshold,
        },
        "xgboost": {"threshold": FINAL_THRESHOLD},
        "validation": {
            "all": alert_overlap(isolation_alerts, xgboost_alerts),
            "without_recorded_failure": alert_overlap(
                isolation_alerts[~recorded_failure], xgboost_alerts[~recorded_failure]
            ),
            "with_recorded_failure": alert_overlap(
                isolation_alerts[recorded_failure], xgboost_alerts[recorded_failure]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        if dataset_sha256 != BENCHMARK_SHA256:
            raise ValueError("The CSV SHA-256 differs from the original benchmark. Use the UCI source file.")
        splits = split_dataset(data)
        results = evaluate_anomalies(splits.train, splits.validation)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    report = {"dataset_sha256": dataset_sha256, "split_seed": DEFAULT_RANDOM_STATE, **results}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
