"""Evaluate a frozen, independently labeled canary rollout and record its review gate."""

import argparse
import csv
import json
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path
from time import time_ns

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

from src.api.canary import BACKENDS, CanaryConfig, CanaryPrediction, assigned_route
from src.api.schemas import PredictionRequest
from src.approve_feedback import governance_experiment, journal, reverify_selection
from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE, load_snapshot_cohort
from src.data.validation import load_dataset
from src.features.schema import FEATURE_COLUMNS
from src.model_registry import registry_lock
from src.models.evaluation import evaluate_predictions
from src.monitoring.canary_feedback import CanaryFeedbackStore, digest, predictor_digest
from src.monitoring.feedback import PredictionNotFound, READINGS
from src.staging_deployment import staging_identity, verify_live_approval
from src.track_experiment import source_tags, tracking_uri
from src.train_feedback import FALSE_POSITIVE_RATE_LIMIT, MIN_RECALL


PROTOCOL = "canary-outcome-rollout-v1"
APPROVAL_FAILURE = "The pinned approval or serving Champion is no longer valid."
POLICY = {"minimum_labeled_per_route": 20, "minimum_per_class": 5, "minimum_label_coverage": 0.8,
          "maximum_p95_ms": 5000, "minimum_recall": MIN_RECALL,
          "maximum_false_positive_rate": FALSE_POSITIVE_RATE_LIMIT}


def valid_prediction(config: CanaryConfig, event: dict) -> bool:
    try:
        prediction = CanaryPrediction.model_validate(event["prediction"], strict=True)
    except (ValueError, TypeError):
        return False
    if (prediction.canary_event_id != event["event_id"] or prediction.rollout_id != event["rollout_id"]
            or prediction.request_id != event["request_id"] or prediction.assigned_route != event["assigned_route"]
            or not 0 <= prediction.decision_threshold <= 1
            or prediction.alert != (prediction.failure_probability >= prediction.decision_threshold)
            or (prediction.served_route != prediction.assigned_route) != bool(prediction.fallback_reason)):
        return False
    if event["feedback_source"] not in (None, config.challenger.model_source):
        return False
    if prediction.served_route == "champion" and prediction.model_source != "benchmark":
        return False
    identity = getattr(config, prediction.served_route).model_dump()
    return all(getattr(prediction, key) == value for key, value in identity.items())


def evaluate_events(config: CanaryConfig, events: list[dict], excluded_predictors: set[str], *, approval_valid: bool) -> dict:
    request_counts = Counter(event["request_id"] for event in events)
    predictor_counts = Counter(event["predictor_sha256"] for event in events)
    assignments, served = Counter(), Counter()
    statuses = Counter(event["status"] for event in events)
    direct = {route: [] for route in BACKENDS}
    qualified = {route: [] for route in BACKENDS}
    fallback = invalid = duplicates = overlap = 0
    for event in events:
        route = event["assigned_route"]
        assignments[route] += 1
        repeated = request_counts[event["request_id"]] > 1 or predictor_counts[event["predictor_sha256"]] > 1
        seen = event["predictor_sha256"] in excluded_predictors
        duplicates += int(repeated)
        overlap += int(seen)
        if assigned_route(event["request_id"], config.percentage) != route:
            invalid += 1
            continue
        if event["status"] != "completed":
            continue
        prediction = event["prediction"]
        actual_route = prediction.get("served_route") if isinstance(prediction, dict) else None
        if actual_route in BACKENDS:
            served[actual_route] += 1
            fallback += int(actual_route != route or bool(prediction.get("fallback_reason")))
        if not valid_prediction(config, event):
            invalid += 1
            continue
        if prediction["served_route"] != route or prediction.get("fallback_reason"):
            continue
        direct[route].append(event)
        if not repeated and not seen and event["actual_failure"] is not None:
            if event["actual_failure"] not in (0, 1) or event["feedback_source"] != config.challenger.model_source:
                invalid += 1
                continue
            qualified[route].append(event)

    rollback_reasons, hold_reasons, groups = [], [], {}
    if not approval_valid:
        rollback_reasons.append(APPROVAL_FAILURE)
    if statuses["failed"] or fallback or invalid:
        rollback_reasons.append("The rollout contains failed predictions, fallback, or inconsistent identities or feedback.")
    if statuses["pending"]:
        hold_reasons.append("Some recorded requests have no completed outcome.")
    for route in BACKENDS:
        rows = qualified[route]
        labels = pd.Series([row["actual_failure"] for row in rows], dtype=int)
        coverage = len(rows) / len(direct[route]) if direct[route] else 0.0
        class_counts = {str(label): int((labels == label).sum()) for label in (0, 1)}
        p95 = float(np.percentile([row["latency_ms"] for row in direct[route]], 95)) if direct[route] else None
        enough = (len(rows) >= POLICY["minimum_labeled_per_route"] and min(class_counts.values()) >= POLICY["minimum_per_class"]
                  and coverage >= POLICY["minimum_label_coverage"])
        metrics = None
        if labels.nunique() == 2:
            scores = np.array([row["prediction"]["failure_probability"] for row in rows])
            metrics = evaluate_predictions(labels, scores, threshold=getattr(config, route).decision_threshold)
            metrics["prevalence"] = float(labels.mean())
            metrics["false_positive_rate"] = metrics["false_positives"] / class_counts["0"]
        if not enough:
            hold_reasons.append(f"{route} lacks sufficient independent labeled observations, class coverage, or label coverage.")
        if p95 is not None and p95 > POLICY["maximum_p95_ms"]:
            rollback_reasons.append(f"{route} routing latency exceeds the configured p95 budget.")
        groups[route] = {"assigned": assignments[route], "served": served[route], "direct_predictions": len(direct[route]),
                         "qualified_labeled": len(rows), "class_counts": class_counts, "label_coverage": coverage,
                         "latency_p95_ms": p95, "sufficient": enough, "metrics": metrics}
    if all(group["sufficient"] for group in groups.values()):
        champion, challenger = (groups[route]["metrics"] for route in BACKENDS)
        if (challenger["average_precision"] <= challenger["prevalence"]
                or challenger["recall"] < POLICY["minimum_recall"]
                or challenger["false_positive_rate"] > POLICY["maximum_false_positive_rate"]):
            rollback_reasons.append("Challenger does not meet absolute quality criteria.")
        if (challenger["average_precision"] + 1e-12 < champion["average_precision"]
                or challenger["recall"] + 1e-12 < champion["recall"]
                or challenger["false_positive_rate"] > champion["false_positive_rate"] + 1e-12):
            rollback_reasons.append("Challenger underperforms Champion on ranking, recall, or false-positive rate.")
    decision = "rollback_review" if rollback_reasons else ("hold" if hold_reasons else "advance_rollout_review")
    return {"decision": decision, "reasons": rollback_reasons + hold_reasons, "approval_valid": approval_valid,
            "counts": {"attempts": len(events), "completed": statuses["completed"], "failed": statuses["failed"],
                       "pending": statuses["pending"], "fallback": fallback, "invalid": invalid,
                       "duplicate_events": duplicates, "overlap_events": overlap}, "groups": groups}


def digest_predictors(rows) -> set[str]:
    return {predictor_digest(PredictionRequest.model_validate(dict(zip(READINGS, row, strict=True)))) for row in rows}


def rollout_lineage(client: MlflowClient, store: Path, snapshots: Path, benchmark: Path,
                    config: CanaryConfig) -> tuple[dict, set[str], bool, dict]:
    source = config.challenger.model_source
    with registry_lock(store):
        experiment = governance_experiment(client, store, source, create=False)
        _, history, _ = journal(client, experiment, source)
        original = next((event for event in history if event["run_id"] == config.challenger.approval_run_id
                         and event["action"] == "approve"), None)
    if original is None:
        raise ValueError("The rollout does not reference an applied approval decision.")
    selection = original["after"]
    proof = selection["proof"]
    expected_champion = {"model_run_id": proof["champion"]["run_id"], "model_version": proof["champion"]["model_version"],
                         "decision_threshold": proof["champion"]["decision_threshold"]}
    expected_challenger = {**staging_identity(selection), "decision_threshold": proof["challenger"]["decision_threshold"]}
    if config.champion.model_dump() != expected_champion or config.challenger.model_dump() != expected_challenger:
        raise ValueError("The rollout configuration differs from the applied approval evidence.")
    snapshot_ids = {"training_snapshot_id": proof["challenger"]["training_snapshot_id"],
                    "evaluation_snapshot_id": proof["evaluation_snapshot_id"]}
    excluded = set()
    for snapshot_id in snapshot_ids.values():
        manifest, rows, _ = load_snapshot_cohort(snapshots, snapshot_id, benchmark)
        if manifest["qualification"]["feedback_source"] != source:
            raise ValueError("The prior feedback snapshots belong to a different source.")
        excluded.update(digest_predictors(row[:-1] for row in rows))
    data, benchmark_digest = load_dataset(benchmark)
    if benchmark_digest != BENCHMARK_SHA256:
        raise ValueError("Canary evaluation requires the original verified AI4I benchmark.")
    excluded.update(digest_predictors(data.loc[:, list(FEATURE_COLUMNS)].itertuples(index=False, name=None)))
    approval_valid = False
    try:
        # Replay the independent evidence outside the registry lock so serving health checks can proceed.
        reverify_selection(client, source, selection, snapshots, benchmark)
        approval_valid = True
    except (ValueError, OSError, KeyError, TypeError, MlflowException):
        pass
    return {"approval_run_id": config.challenger.approval_run_id, "shadow_run_id": proof["shadow_run_id"],
            "shadow_sha256": proof["shadow_sha256"], "benchmark_sha256": benchmark_digest, **snapshot_ids}, excluded, approval_valid, selection


def record_run(client: MlflowClient, store: Path, report: dict, lineage: dict) -> None:
    name = f"MachineGuard AI / canary outcome {report['feedback_source']}"
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name, artifact_location=(store / "artifacts").as_uri())
    run = client.create_run(experiment_id, tags={**lineage, "evaluation.scope": PROTOCOL,
                            "canary.decision": report["decision"], "dataset.source": report["feedback_source"]}, run_name="canary-rollout-review")
    report["run_id"] = run.info.run_id
    try:
        for key in ("rollout_id", "configuration_sha256", "snapshot_sha256", "feedback_source", "observed_review", "decision"):
            client.log_param(run.info.run_id, key, report[key])
        metrics = {**report["counts"]}
        for route, group in report["groups"].items():
            metrics.update({f"{route}_{key}": group[key] for key in ("assigned", "served", "qualified_labeled", "label_coverage")})
            if group["latency_p95_ms"] is not None:
                metrics[f"{route}_latency_p95_ms"] = group["latency_p95_ms"]
            metrics.update({f"{route}_{key}": value for key, value in (group["metrics"] or {}).items()})
        timestamp = time_ns() // 1_000_000
        client.log_batch(run.info.run_id, metrics=[Metric(key, float(value), timestamp, 0) for key, value in metrics.items()])
        client.log_dict(run.info.run_id, report, "evidence/canary-rollout-review.json")
    except Exception:
        client.set_terminated(run.info.run_id, status="FAILED")
        raise
    client.set_terminated(run.info.run_id, status="FINISHED")


def evaluate_rollout(database: Path, rollout_id: str, store: Path, snapshots: Path, benchmark: Path,
                     repository: Path, *, allow_demo: bool, observed_review: str | None = None,
                     record: bool = True) -> dict:
    if not database.is_file():
        raise ValueError("The canary journal database is missing.")
    rollout, events = CanaryFeedbackStore(database).snapshot(rollout_id)
    config = CanaryConfig.model_validate(rollout["configuration"])
    config.check_source()
    source = config.challenger.model_source
    if (rollout["source"] != source or (source == "demo") != allow_demo
            or (source == "demo" and observed_review is not None)
            or (source == "observed" and not (observed_review or "").strip())):
        raise ValueError("Use --allow-demo for demo evidence or provide an independent --observed-review for observed evidence.")
    lineage = source_tags(repository)
    if lineage["source.git_dirty"] != "false":
        raise ValueError("Evaluate canary outcomes from a committed, clean checkout.")
    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri(store))
    proof, excluded, valid, selection = rollout_lineage(client, store, snapshots, benchmark, config)
    report = {"protocol": PROTOCOL, "rollout_id": rollout_id, "feedback_source": source,
              "configuration": config.model_dump(), "configuration_sha256": rollout["configuration_sha256"],
              "snapshot_sha256": digest({"rollout": rollout, "events": events}), "observed_review": observed_review or "",
              "source_commit": lineage["mlflow.source.git.commit"], "policy": POLICY, "lineage": proof,
              **evaluate_events(config, events, excluded, approval_valid=valid)}
    with registry_lock(store):
        if valid:
            try:
                verify_live_approval(client, store, source, selection)
            except (ValueError, OSError, KeyError, TypeError, MlflowException):
                report["approval_valid"] = False
                report["decision"] = "rollback_review"
                report["reasons"].insert(0, APPROVAL_FAILURE)
        if record:
            record_run(client, store, report, lineage)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-id", required=True)
    parser.add_argument("--database", type=Path, default=Path("canary/events.sqlite3"))
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--observed-review", help="Reference to the independent observed outcome review")
    args = parser.parse_args()
    try:
        report = evaluate_rollout(args.database, args.rollout_id, args.store, args.snapshot_store, args.data, args.repository,
                                  allow_demo=args.allow_demo, observed_review=args.observed_review)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, sqlite3.Error, PredictionNotFound, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["decision"] != "advance_rollout_review":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
