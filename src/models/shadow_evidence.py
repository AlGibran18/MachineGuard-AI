"""Independently recheck a completed shadow evaluation before an approval decision."""

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from mlflow import MlflowClient

from src.data.feedback_snapshots import load_snapshot_cohort
from src.evaluate_shadow import PROTOCOL, comparison_failures, replay_shadow, require_independent_cohort
from src.features.preprocessing import DataPartition
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_registry import MODEL_NAME
from src.models.artifacts import MANIFEST_TAG, load_serving_artifact
from src.models.deployment import resolve_champion
from src.models.feedback_artifacts import load_feedback_candidate, read_evidence


def evidence_digest(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def stable_replay(replay: dict) -> dict:
    """Pipeline latency is measured anew on every replay; all other evidence must agree."""
    return {**replay, "models": {name: {key: value for key, value in result.items() if key != "latency_ms"}
                                for name, result in replay["models"].items()}}


def verify_shadow_evidence(client: MlflowClient, source: str, run_id: str,
                           snapshots: Path, benchmark: Path) -> dict:
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Choose a valid shadow MLflow run ID.")
    run = client.get_run(run_id)
    tags, params = run.data.tags, run.data.params
    if (run.info.status != "FINISHED" or tags.get("evaluation.scope") != PROTOCOL
            or tags.get("dataset.source") != source or tags.get("source.git_dirty") != "false"
            or not re.fullmatch(r"[a-f0-9]{40}", tags.get("mlflow.source.git.commit", ""))
            or tags.get("shadow.decision") not in ("eligible_for_review", "rejected")
            or params.get("protocol") != PROTOCOL):
        raise ValueError("The shadow run must be a complete evaluation for the selected source.")
    with TemporaryDirectory(prefix="shadow-evidence-") as staging:
        report = read_evidence(client, run_id, "shadow-evaluation", staging)
        recorded_manifest = read_evidence(client, run_id, "evaluation-snapshot", staging)

    snapshot_id = params.get("evaluation_snapshot_id", "")
    manifest, rows, prediction_ids = load_snapshot_cohort(snapshots, snapshot_id, benchmark)
    if (manifest != recorded_manifest or manifest["qualification"]["feedback_source"] != source
            or report.get("run_id") != run_id or report.get("protocol") != PROTOCOL
            or report.get("feedback_source") != source or report.get("evaluation_snapshot_id") != snapshot_id
            or report.get("source_commit") != tags.get("mlflow.source.git.commit")
            or report.get("evaluation_review") != params.get("evaluation_review")
            or (source == "observed" and not params.get("evaluation_review", "").strip())
            or (source == "demo" and params.get("evaluation_review"))):
        raise ValueError("The shadow report and evaluation snapshot lineage are inconsistent.")

    selection = resolve_champion(client)
    champion_run = client.get_run(selection.run_id)
    champion = load_serving_artifact(client, champion_run)
    primary_identity = {**asdict(selection), "registry_model": MODEL_NAME, "decision_threshold": champion.threshold,
                        "manifest_sha256": champion_run.data.tags[MANIFEST_TAG]}
    if (report.get("champion") != primary_identity or report.get("champion_after") != selection.model_version
            or params.get("champion_version") != selection.model_version or params.get("champion_run_id") != selection.run_id
            or params.get("champion_threshold") != str(champion.threshold)):
        raise ValueError("The shadow evidence refers to a different or stale champion.")
    challenger = load_feedback_candidate(client, source, params.get("challenger_version", ""), snapshots, benchmark)
    if (report.get("challenger") != challenger.identity or params.get("challenger_run_id") != challenger.identity["run_id"]
            or params.get("training_snapshot_id") != challenger.identity["training_snapshot_id"]
            or params.get("challenger_threshold") != str(challenger.artifact.threshold)):
        raise ValueError("The shadow evidence refers to a different challenger artifact.")
    require_independent_cohort(challenger.training_rows, challenger.training_prediction_ids, rows, prediction_ids)

    data = pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])
    partition = DataPartition(data.loc[:, list(FEATURE_COLUMNS)], data[TARGET_COLUMN])
    replay = replay_shadow(partition, champion, challenger.artifact)
    failures = comparison_failures(replay)
    decision = "rejected" if failures else "eligible_for_review"
    if (any(result["errors"] for result in replay["models"].values())
            or stable_replay(report["replay"]) != stable_replay(replay)
            or report.get("observations") != len(partition.y) or report.get("failures") != int(partition.y.sum())
            or report.get("gate_failures") != failures or report.get("decision") != decision
            or tags.get("shadow.decision") != decision):
        raise ValueError("The recorded shadow metrics or gate do not reproduce on the independent cohort.")
    expected_metrics = {"evaluation_observations": len(partition.y), "evaluation_failures": int(partition.y.sum())}
    for name, result in replay["models"].items():
        expected_metrics[f"{name}_errors"] = result["errors"]
        expected_metrics.update({f"{name}_{key}": value for key, value in result["metrics"].items()})
        latency = report["replay"]["models"][name]["latency_ms"]
        if set(latency) != {"mean", "p50", "p95"} or any(not math.isfinite(value) or value < 0 for value in latency.values()):
            raise ValueError("The recorded shadow latency evidence is invalid.")
        expected_metrics.update({f"{name}_latency_{key}_ms": value for key, value in latency.items()})
    expected_metrics.update({f"alerts_{key}": value for key, value in replay["alert_agreement"].items()})
    if any(run.data.metrics.get(key) != value for key, value in expected_metrics.items()):
        raise ValueError("The MLflow metrics differ from the reproduced shadow evidence.")
    return {"shadow_run_id": run_id, "shadow_sha256": evidence_digest(report), "feedback_source": source,
            "decision": decision, "evaluation_snapshot_id": snapshot_id,
            "evaluation_source_commit": report["source_commit"], "evaluation_review": report["evaluation_review"],
            "champion": primary_identity,
            "challenger": challenger.identity}
