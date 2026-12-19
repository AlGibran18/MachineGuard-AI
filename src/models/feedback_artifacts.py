"""Reverify a registered feedback candidate and its original evaluation evidence."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import skops.io
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data.feedback_snapshots import load_snapshot_cohort
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.artifacts import MODEL_FILE, TRUSTED_MODEL_TYPES, ModelArtifact, package_hashes
from src.train_feedback import (FALSE_POSITIVE_RATE_LIMIT, MIN_RECALL, MODEL_NAMES, MODEL_PATH,
                                PROTOCOL, evaluate_partition, partition_summary, quality_gate)


@dataclass(frozen=True)
class FeedbackCandidate:
    artifact: ModelArtifact
    identity: dict
    training_rows: list[tuple]
    training_prediction_ids: set[str]


def read_evidence(client: MlflowClient, run_id: str, name: str, staging: str) -> dict:
    path = Path(client.download_artifacts(run_id, f"evidence/{name}.json", dst_path=staging))
    return json.loads(path.read_text(encoding="utf-8"))


def load_feedback_candidate(client: MlflowClient, source: str, number: str,
                            snapshot_store: Path, benchmark: Path) -> FeedbackCandidate:
    if source not in MODEL_NAMES or not re.fullmatch(r"[1-9][0-9]*", number):
        raise ValueError("Choose a feedback source and a positive registry version.")
    name = MODEL_NAMES[source]
    registered = client.get_model_version(name, number)
    if registered.status != "READY" or not registered.run_id:
        raise ValueError("Choose a ready feedback model version linked to a run.")
    run = client.get_run(registered.run_id)
    params, tags = run.data.params, run.data.tags
    snapshot_id = params.get("dataset_sha256", "")
    threshold = float(params.get("decision_threshold", "nan"))
    model_source = f"{run.info.artifact_uri.rstrip('/')}/{MODEL_PATH}"
    if (run.info.status != "FINISHED" or tags.get("feedback.gate") != "eligible"
            or tags.get("dataset.source") != source or tags.get("dataset.snapshot_id") != snapshot_id
            or tags.get("evaluation.scope") != PROTOCOL or tags.get("threshold.source") != "validation"
            or tags.get("source.git_dirty") != "false" or not tags.get("mlflow.source.git.commit")
            or params.get("protocol") != PROTOCOL or params.get("split_seed") != str(DEFAULT_RANDOM_STATE)
            or params.get("false_positive_rate_limit") != str(FALSE_POSITIVE_RATE_LIMIT)
            or params.get("minimum_recall") != str(MIN_RECALL) or not 0 <= threshold <= 1
            or registered.source != model_source or registered.tags.get("dataset.sha256") != snapshot_id
            or registered.tags.get("evaluation.scope") != PROTOCOL
            or (source == "observed" and not params.get("observed_review", "").strip())
            or (source == "demo" and params.get("observed_review"))):
        raise ValueError("Feedback registry identity, run lineage, or quality gate is inconsistent.")

    manifest, rows, prediction_ids = load_snapshot_cohort(snapshot_store, snapshot_id, benchmark)
    if manifest["qualification"]["feedback_source"] != source:
        raise ValueError("The original feedback snapshot has a different source.")
    splits = split_dataset(pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN]))
    partitions = {"train": splits.train, "validation": splits.validation, "test": splits.test}
    expected_partitions = {key: partition_summary(partition) for key, partition in partitions.items()}

    with TemporaryDirectory(prefix="feedback-verify-") as staging:
        report = read_evidence(client, run.info.run_id, "feedback-evaluation", staging)
        recorded_manifest = read_evidence(client, run.info.run_id, "snapshot-manifest", staging)
        digests = read_evidence(client, run.info.run_id, "model-sha256", staging)
        if (recorded_manifest != manifest or report.get("run_id") != run.info.run_id
                or report.get("model_version") != number or report.get("registry_model") != name
                or report.get("snapshot_id") != snapshot_id or report.get("feedback_source") != source
                or report.get("source_commit") != tags.get("mlflow.source.git.commit")
                or report.get("protocol") != PROTOCOL or report.get("split_seed") != DEFAULT_RANDOM_STATE
                or report.get("candidate") != tags.get("model.family") or report.get("decision_threshold") != threshold
                or report.get("decision") != "eligible" or report.get("gate_failures") != []
                or report.get("artifact_verification") != "passed" or report.get("partitions") != expected_partitions):
            raise ValueError("The feedback candidate's recorded evaluation evidence is inconsistent.")
        directory = Path(client.download_artifacts(run.info.run_id, MODEL_PATH, dst_path=staging))
        if package_hashes(directory) != digests:
            raise ValueError("The feedback model differs from its recorded file checksums.")
        model = skops.io.load(directory / MODEL_FILE, trusted=TRUSTED_MODEL_TYPES)

    classifier = model.steps[-1][1]
    family = {"xgboost": XGBClassifier, "logistic-regression": LogisticRegression}.get(report["candidate"])
    if (family is None or not isinstance(classifier, family)
            or tuple(model.feature_names_in_) != FEATURE_COLUMNS or tuple(model.classes_) != (0, 1)):
        raise ValueError("The feedback pipeline differs from the declared model family or input schema.")
    evaluations = {name: evaluate_partition(partitions[name], model.predict_proba(partitions[name].X)[:, 1], threshold)
                   for name in ("validation", "test")}
    if quality_gate(evaluations) or any(
        set(report.get("metrics", {}).get(cohort, {})) != set(metrics)
        or any(not np.isclose(value, report["metrics"][cohort][metric], rtol=1e-10, atol=1e-12)
               for metric, value in metrics.items()) for cohort, metrics in evaluations.items()
    ):
        raise ValueError("The feedback model does not reproduce its eligible validation and test evidence.")
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    identity = {"registry_model": name, "version": number, "run_id": run.info.run_id,
                "training_snapshot_id": snapshot_id, "feedback_source": source, "model_family": report["candidate"],
                "decision_threshold": threshold, "source_commit": report["source_commit"], "package_sha256": digest}
    return FeedbackCandidate(ModelArtifact(model, threshold), identity, rows, prediction_ids)
