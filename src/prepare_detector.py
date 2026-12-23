"""Create or reuse the verified AI4I reference anomaly detector in the MLflow store."""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.anomaly.artifacts import (
    DETECTOR_MODEL, REFERENCE_ALIAS, ReferenceDetector, load_reference_detector, record_detector,
)
from src.anomaly.isolation_forest import (
    BENCHMARK_THRESHOLD, BENCHMARK_VALIDATION_FLAGS, AnomalyDetector, fit_isolation_forest,
)
from src.data.ai4i import BENCHMARK_DVC_MD5, BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.features.preprocessing import DataSplits, split_dataset
from src.monitoring.live_drift import REFERENCE_TAG, record_drift_reference
from src.track_experiment import source_tags, tracking_uri


def existing_detector(store: Path) -> ReferenceDetector | None:
    if not (store / "tracking.db").is_file():
        return None
    try:
        return load_reference_detector(MlflowClient(tracking_uri=tracking_uri(store)))
    except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
        print(f"No reusable anomaly detector. {error}", file=sys.stderr)
        return None


def drift_reference_recorded(store: Path, reference: ReferenceDetector) -> bool:
    run = MlflowClient(tracking_uri=tracking_uri(store)).get_run(reference.run_id)
    return REFERENCE_TAG in run.data.tags


def prepare_drift_reference(store: Path, reference: ReferenceDetector, data_path: Path) -> None:
    """Add the drift reference to a detector run. A missing dataset does not make the detector unusable."""
    try:
        data, dataset_sha256 = load_dataset(data_path)
        if dataset_sha256 != BENCHMARK_SHA256:
            raise ValueError("The CSV SHA-256 differs from the original benchmark.")
        client = MlflowClient(tracking_uri=tracking_uri(store))
        record_drift_reference(client, reference.run_id, split_dataset(data).train.X)
    except (OSError, ValueError, MlflowException) as error:
        print(f"Drift monitoring stays unavailable. {error}", file=sys.stderr)


def fit_benchmark_detector(splits: DataSplits) -> AnomalyDetector:
    """Fit the detector and require the published benchmark threshold and validation flags."""
    detector = fit_isolation_forest(splits.train)
    flags = int(detector.flag(splits.validation.X).sum())
    if not np.isclose(detector.threshold, BENCHMARK_THRESHOLD, rtol=1e-9, atol=0) or flags != BENCHMARK_VALIDATION_FLAGS:
        raise ValueError(
            f"The detector does not reproduce the benchmark. Threshold {detector.threshold}, {flags} validation flags."
        )
    return detector


def create_detector(data_path: Path, store: Path, repository: Path) -> ReferenceDetector:
    """Fit the benchmark detector on the verified AI4I CSV and make it the reference."""
    data, dataset_sha256 = load_dataset(data_path)
    if dataset_sha256 != BENCHMARK_SHA256:
        raise ValueError("The CSV SHA-256 differs from the original benchmark. Restore the UCI source file.")
    splits = split_dataset(data)
    detector = fit_benchmark_detector(splits)
    tags = {**source_tags(repository.resolve()), "dataset.dvc_md5": BENCHMARK_DVC_MD5, "model.family": "isolation-forest"}
    return record_detector(store, detector, splits, tags)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    parser.add_argument(
        "--repository", type=Path, default=Path(__file__).resolve().parents[1], help="Git checkout used for lineage",
    )
    args = parser.parse_args()
    try:
        existing = existing_detector(args.store)
        reference = existing or create_detector(args.data, args.store, args.repository)
        if not drift_reference_recorded(args.store, reference):
            prepare_drift_reference(args.store, reference, args.data)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps({
        "model": DETECTOR_MODEL, "alias": REFERENCE_ALIAS, "version": reference.version, "run_id": reference.run_id,
        "anomaly_threshold": reference.detector.threshold, "reused": existing is not None,
    }, indent=2))


if __name__ == "__main__":
    main()
