"""Train, verify, register, and evaluate a benchmark candidate as one repeatable request."""

import argparse
import csv
import json
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.model_registry import EVIDENCE_TAG, MODEL_NAME, ModelRegistry, registry_lock
from src.models.artifacts import require_verified_run
from src.track_experiment import EXPERIMENT_NAME, source_tags, tracking_uri, train_benchmark
from src.validate_feedback import qualify_feedback


REQUEST_TAG = "retrain.request_id"
CONFIG_TAG = "retrain.config"
ROLE_TAG = "retrain.role"
COMPLETED_TAG = "retrain.completed"


def request_runs(client: MlflowClient, request_id: str):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return []
    return client.search_runs([experiment.experiment_id], filter_string=f"tags.`{REQUEST_TAG}` = '{request_id}'")


def report_path(request_id: str) -> str:
    return f"evidence/retraining/{request_id}.json"


def completed_report(client: MlflowClient, runs, request_id: str, configuration: dict) -> dict | None:
    for run in runs:
        if run.data.tags.get(ROLE_TAG) != "candidate":
            continue
        path = report_path(request_id)
        artifacts = client.list_artifacts(run.info.run_id, "evidence/retraining")
        if not any(artifact.path == path for artifact in artifacts):
            if run.data.tags.get(COMPLETED_TAG) == "true":
                raise ValueError("The completed retraining report is missing.")
            continue
        require_verified_run(run)
        report = json.loads(Path(client.download_artifacts(run.info.run_id, path)).read_text(encoding="utf-8"))
        if report.get("request_id") != request_id or report.get("run_id") != run.info.run_id or report.get("configuration") != configuration:
            raise ValueError("The stored retraining report differs from the request.")
        if run.data.tags.get(COMPLETED_TAG) != "true":
            client.set_tag(run.info.run_id, COMPLETED_TAG, "true")
        return report
    return None


def run_or_train(client: MlflowClient, runs, role: str, tags: dict[str, str], data: Path,
                 store: Path, repository: Path, candidate: str | None) -> str:
    finished = [run for run in runs if run.data.tags.get(ROLE_TAG) == role and run.info.status == "FINISHED"]
    if len(finished) > 1:
        raise ValueError("The retraining request has multiple finished runs for one role.")
    if finished:
        require_verified_run(finished[0])
        return finished[0].info.run_id
    for run in runs:
        if run.data.tags.get(ROLE_TAG) == role and run.info.status == "RUNNING":
            client.set_terminated(run.info.run_id, status="FAILED")
    return train_benchmark(data, store, repository, candidate, extra_tags={**tags, ROLE_TAG: role})


def verify_request_lineage(client: MlflowClient, run_id: str, configuration: dict) -> None:
    run = client.get_run(run_id)
    require_verified_run(run)
    if (
        run.data.tags.get("mlflow.source.git.commit") != configuration["git_commit"]
        or run.data.params.get("dataset_sha256") != configuration["dataset_sha256"]
    ):
        raise ValueError("The retraining run lineage differs from the recorded request.")


def reconcile_gate(client: MlflowClient, gate: dict, run_id: str, number: str) -> dict:
    if gate["decision"] != "already_champion":
        return gate
    version = client.get_model_version(MODEL_NAME, number)
    evidence = version.tags.get(EVIDENCE_TAG)
    if not evidence:
        raise ValueError("The current champion is missing its gate evidence.")
    recorded = json.loads(Path(client.download_artifacts(run_id, evidence)).read_text(encoding="utf-8"))
    if (
        recorded.get("decision") != "eligible" or recorded.get("operation") not in ("promotion", "rollback", "bootstrap")
        or recorded.get("version") != number or recorded.get("candidate", {}).get("run_id") != run_id
    ):
        raise ValueError("The current champion has inconsistent gate evidence.")
    return {**recorded, "champion": number, "reconciled_existing_champion": True}


def retrain(
    data: Path, store: Path, repository: Path, candidate: str, request_id: str,
    *, promote: bool = False, initialize_champion: bool = False,
    feedback: Path | None = None, feedback_sha256: str | None = None,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", request_id):
        raise ValueError("Use a request ID of 1–80 letters, numbers, dots, underscores, or hyphens.")
    if candidate not in ("xgboost", "logistic-regression"):
        raise ValueError("Unsupported candidate model family.")
    if feedback_sha256 is not None and feedback is None:
        raise ValueError("A feedback checksum requires a feedback export.")
    _, dataset_digest = load_dataset(data)
    if dataset_digest != BENCHMARK_SHA256:
        raise ValueError("Restore the original AI4I benchmark before retraining.")
    readiness = qualify_feedback(feedback, data, expected_sha256=feedback_sha256) if feedback else None
    lineage = source_tags(repository)
    configuration = {
        "candidate": candidate, "promote": promote, "initialize_champion": initialize_champion,
        "git_commit": lineage["mlflow.source.git.commit"],
        "dataset_sha256": dataset_digest, "feedback_sha256": readiness["sha256"] if readiness else None,
    }
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    tags = {REQUEST_TAG: request_id, CONFIG_TAG: encoded}

    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        registry = ModelRegistry(client, data)
        runs = request_runs(client, request_id)
        if any(run.data.tags.get(CONFIG_TAG) != encoded for run in runs):
            raise ValueError("This request ID already belongs to a different retraining configuration.")
        previous_report = completed_report(client, runs, request_id, configuration)
        if previous_report is not None:
            return previous_report

        bootstrap = None
        if registry.champion_version() is None:
            if not initialize_champion:
                raise ValueError("Initialize a benchmark champion first or pass --initialize-champion.")
            baseline = run_or_train(client, runs, "bootstrap", tags, data, store, repository, None)
            verify_request_lineage(client, baseline, configuration)
            registration = registry.register(baseline)
            bootstrap = registry.bootstrap(registration["version"])
        champion_before = registry.champion_version()
        run_id = run_or_train(client, runs, "candidate", tags, data, store, repository, candidate)
        verify_request_lineage(client, run_id, configuration)
        registration = registry.register(run_id)
        number = registration["version"]
        gate = reconcile_gate(client, registry.evaluate(number, promote=promote), run_id, number)
        report = {
            "request_id": request_id, "completed_at": datetime.now(timezone.utc).isoformat(),
            "configuration": configuration, "training_source": "verified-ai4i-benchmark",
            "source_git_dirty": client.get_run(run_id).data.tags["source.git_dirty"],
            "feedback_readiness": readiness, "bootstrap": bootstrap, "run_id": run_id,
            "model_version": number, "champion_before": champion_before, "champion_after": registry.champion_version(),
            "decision": gate["decision"], "gate": gate,
        }
        client.log_dict(run_id, report, report_path(request_id))
        client.set_tag(run_id, COMPLETED_TAG, "true")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--candidate", choices=("xgboost", "logistic-regression"), default="xgboost")
    parser.add_argument("--request-id", default=uuid4().hex)
    parser.add_argument("--initialize-champion", action="store_true")
    parser.add_argument("--promote", action="store_true", help="Promote an eligible candidate through the registry gate")
    parser.add_argument("--feedback", type=Path, help="Review a feedback export alongside benchmark training")
    parser.add_argument("--feedback-sha256")
    args = parser.parse_args()
    try:
        report = retrain(args.data, args.store, args.repository, args.candidate, args.request_id,
                         promote=args.promote, initialize_champion=args.initialize_champion,
                         feedback=args.feedback, feedback_sha256=args.feedback_sha256)
    except (OSError, ValueError, KeyError, csv.Error, sqlite3.Error, yaml.YAMLError,
            MlflowException, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["decision"] == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
