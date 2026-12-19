"""Train and evaluate a candidate from an immutable feedback dataset version."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE, load_snapshot
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_registry import registry_lock
from src.models.artifacts import TRUSTED_MODEL_TYPES, model_dependencies, package_hashes
from src.models.boosting import build_xgboost
from src.models.evaluation import evaluate_predictions, threshold_within_false_positive_budget
from src.models.logistic import build_logistic_baseline
from src.track_experiment import source_tags, tracking_uri


PROTOCOL = "feedback-distinct-stratified-v1"
FALSE_POSITIVE_RATE_LIMIT = 0.10
MIN_RECALL = 0.50
MODEL_NAMES = {source: f"machineguard-feedback-{source}-candidate" for source in ("demo", "observed")}
MODEL_PATH = "feedback-model"


def partition_summary(partition) -> dict:
    members = sorted(int(index) for index in partition.y.index)
    encoded = json.dumps(members, separators=(",", ":")).encode()
    return {
        "rows": len(members),
        "failures": int(partition.y.sum()),
        "membership_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def evaluate_partition(partition, scores: np.ndarray, threshold: float) -> dict:
    metrics = evaluate_predictions(partition.y, scores, threshold=threshold)
    metrics["prevalence"] = float(partition.y.mean())
    metrics["false_positive_rate"] = metrics["false_positives"] / (len(partition.y) - int(partition.y.sum()))
    return metrics


def quality_gate(evaluations: dict) -> list[str]:
    failures = []
    for cohort, metrics in evaluations.items():
        if metrics["average_precision"] <= metrics["prevalence"]:
            failures.append(f"{cohort}: Average Precision must exceed the constant-score baseline.")
        if metrics["recall"] < MIN_RECALL:
            failures.append(f"{cohort}: Recall is below the minimum.")
        if metrics["false_positive_rate"] > FALSE_POSITIVE_RATE_LIMIT:
            failures.append(f"{cohort}: False-positive rate exceeds the limit.")
    return failures


def train_feedback(snapshot_id: str, snapshot_store: Path, benchmark: Path, store: Path, repository: Path,
                   *, candidate: str = "xgboost", allow_demo: bool = False, observed_review: str | None = None) -> dict:
    if candidate not in ("xgboost", "logistic-regression"):
        raise ValueError("Unsupported feedback candidate family.")
    manifest, rows = load_snapshot(snapshot_store, snapshot_id, benchmark)
    source = manifest["qualification"]["feedback_source"]
    if source == "demo" and (not allow_demo or observed_review is not None):
        raise ValueError("Demo candidate training requires --allow-demo and its own experiment scope.")
    if source == "observed" and (allow_demo or not observed_review or not observed_review.strip()):
        raise ValueError("Observed training requires a recorded data-review reference via --observed-review.")
    lineage = source_tags(repository)
    if lineage["source.git_dirty"] != "false":
        raise ValueError("Train feedback candidates from a committed, clean checkout for reproducible code lineage.")

    # The snapshot supplies sorted distinct predictor rows. Duplicate observations cannot cross partitions.
    data = pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])
    splits = split_dataset(data)
    partitions = {"train": splits.train, "validation": splits.validation, "test": splits.test}
    if any(partition.y.value_counts().min() < 2 for partition in partitions.values()):
        raise ValueError("Each feedback partition requires at least two distinct observations of each class.")
    split_evidence = {name: partition_summary(partition) for name, partition in partitions.items()}

    model = build_xgboost() if candidate == "xgboost" else build_logistic_baseline()
    model.fit(splits.train.X, splits.train.y)
    validation_scores = model.predict_proba(splits.validation.X)[:, 1]
    budget = math.floor(FALSE_POSITIVE_RATE_LIMIT * (len(splits.validation.y) - int(splits.validation.y.sum())))
    threshold = threshold_within_false_positive_budget(splits.validation.y, validation_scores, budget=budget)
    test_scores = model.predict_proba(splits.test.X)[:, 1]
    evaluations = {
        "validation": evaluate_partition(splits.validation, validation_scores, threshold),
        "test": evaluate_partition(splits.test, test_scores, threshold),
    }
    failures = quality_gate(evaluations)
    params = {key: value for key, value in model.steps[-1][1].get_params().items() if value is not None}
    params.update({"dataset_sha256": snapshot_id, "protocol": PROTOCOL, "split_seed": DEFAULT_RANDOM_STATE,
                   "decision_threshold": threshold, "false_positive_rate_limit": FALSE_POSITIVE_RATE_LIMIT,
                   "minimum_recall": MIN_RECALL, "observed_review": observed_review or ""})
    tags = {**lineage, "dataset.source": source, "dataset.snapshot_id": snapshot_id,
            "model.family": candidate, "evaluation.scope": PROTOCOL, "threshold.source": "validation"}
    report = {"snapshot_id": snapshot_id, "feedback_source": source, "protocol": PROTOCOL,
              "split_seed": DEFAULT_RANDOM_STATE, "partitions": split_evidence, "candidate": candidate,
              "decision_threshold": threshold, "decision": "rejected" if failures else "eligible",
              "gate_failures": failures, "metrics": evaluations, "registry_model": MODEL_NAMES[source],
              "model_version": None, "source_commit": lineage["mlflow.source.git.commit"]}

    store = store.resolve()
    with registry_lock(store), TemporaryDirectory(dir=store, prefix="feedback-model-") as temporary:
        client = MlflowClient(tracking_uri=tracking_uri(store))
        experiment_name = f"MachineGuard AI / feedback {source}"
        experiment = client.get_experiment_by_name(experiment_name)
        experiment_id = (experiment.experiment_id if experiment else
                         client.create_experiment(experiment_name, artifact_location=(store / "artifacts").as_uri()))
        run = client.create_run(experiment_id, tags=tags, run_name=f"{candidate}-feedback")
        run_id = run.info.run_id
        report["run_id"] = run_id
        try:
            timestamp = time_ns() // 1_000_000
            client.log_batch(run_id, params=[Param(key, str(value)) for key, value in params.items()],
                             metrics=[Metric(f"{cohort}_{key}", float(value), timestamp, 0)
                                      for cohort, metrics in evaluations.items() for key, value in metrics.items()])
            model_dir = Path(temporary) / "model"
            mlflow.sklearn.save_model(model, str(model_dir),
                                      serialization_format="skops", skops_trusted_types=TRUSTED_MODEL_TYPES,
                                      pyfunc_predict_fn="predict_proba",
                                      pip_requirements=[f"{name}=={release}" for name, release in model_dependencies().items()])
            digests = package_hashes(model_dir)
            client.log_artifacts(run_id, str(model_dir), artifact_path=MODEL_PATH)
            retrieved = Path(client.download_artifacts(run_id, MODEL_PATH, temporary))
            if package_hashes(retrieved) != digests:
                raise ValueError("The stored feedback model artifact differs from the saved model.")
            restored = mlflow.sklearn.load_model(str(retrieved))
            for partition, scores in ((splits.validation, validation_scores), (splits.test, test_scores)):
                actual = restored.predict_proba(partition.X)[:, 1]
                if not np.allclose(actual, scores, rtol=0, atol=1e-12) or not np.array_equal(
                    actual >= threshold, scores >= threshold
                ):
                    raise ValueError("The reloaded feedback model changed holdout scores or alert decisions.")
            report["artifact_verification"] = "passed"
            client.log_dict(run_id, manifest, "evidence/snapshot-manifest.json")
            client.log_dict(run_id, digests, "evidence/model-sha256.json")
            client.set_tag(run_id, "feedback.gate", report["decision"])
            if not failures:
                name = MODEL_NAMES[source]
                try:
                    client.get_registered_model(name)
                except MlflowException as error:
                    if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                        raise
                    client.create_registered_model(name)
                registered = client.create_model_version(name, f"{run.info.artifact_uri.rstrip('/')}/{MODEL_PATH}",
                                                         run_id=run_id, tags={"dataset.sha256": snapshot_id,
                                                                              "evaluation.scope": PROTOCOL})
                if registered.status != "READY":
                    raise ValueError("Feedback model registration did not produce a ready version.")
                report["model_version"] = str(registered.version)
            client.log_dict(run_id, report, "evidence/feedback-evaluation.json")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--candidate", choices=("xgboost", "logistic-regression"), default="xgboost")
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--observed-review", help="Reference to a documented observed-data review")
    args = parser.parse_args()
    try:
        report = train_feedback(args.snapshot_id, args.snapshot_store, args.data, args.store, args.repository,
                                candidate=args.candidate, allow_demo=args.allow_demo, observed_review=args.observed_review)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["decision"] == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
