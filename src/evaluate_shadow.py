"""Replay independent labeled feedback against a pinned champion and challenger."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, time_ns

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE, load_snapshot_cohort
from src.features.preprocessing import DataPartition
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_registry import MODEL_NAME, ModelRegistry, registry_lock
from src.models.artifacts import MANIFEST_TAG, ModelArtifact, load_serving_artifact
from src.models.deployment import resolve_champion
from src.models.feedback_artifacts import load_feedback_candidate
from src.track_experiment import source_tags, tracking_uri
from src.train_feedback import evaluate_partition, quality_gate


PROTOCOL = "paired-shadow-replay-v1"


def require_independent_cohort(training_rows: list[tuple], training_ids: set[str],
                               evaluation_rows: list[tuple], evaluation_ids: set[str]) -> None:
    if training_ids & evaluation_ids:
        raise ValueError("The evaluation snapshot repeats prediction IDs from the candidate dataset.")
    if {row[:-1] for row in training_rows} & {row[:-1] for row in evaluation_rows}:
        raise ValueError("The evaluation snapshot repeats predictor groups from the candidate dataset.")


def score_observation(artifact: ModelArtifact, observation: pd.DataFrame) -> float:
    probabilities = artifact.pipeline.predict_proba(observation)
    if (probabilities.shape != (1, 2) or not np.isfinite(probabilities).all()
            or not (0 <= probabilities).all() or not (probabilities <= 1).all()
            or not np.isclose(probabilities.sum(), 1.0, rtol=1e-6, atol=1e-8)):
        raise ValueError("A shadow model returned invalid probabilities.")
    return float(probabilities[0, 1])


def replay_shadow(partition: DataPartition, champion: ModelArtifact, challenger: ModelArtifact) -> dict:
    """Run the primary first on each observation; a challenger failure cannot alter its outcome."""
    models = {"champion": champion, "challenger": challenger}
    scores = {name: [] for name in models}
    durations = {name: [] for name in models}
    errors = {name: Counter() for name in models}
    for index in range(len(partition.X)):
        observation = partition.X.iloc[[index]]
        for name, artifact in models.items():
            start = perf_counter_ns()
            try:
                score = score_observation(artifact, observation)
            except Exception as error:
                errors[name][type(error).__name__] += 1
                score = None
            finally:
                durations[name].append((perf_counter_ns() - start) / 1_000_000)
            scores[name].append(score)

    report = {"models": {}, "alert_agreement": None, "challenger_minus_champion": None}
    for name, artifact in models.items():
        failed = sum(errors[name].values())
        times = np.asarray(durations[name])
        report["models"][name] = {
            "attempted": len(partition.X), "completed": len(partition.X) - failed, "errors": failed,
            "error_types": dict(errors[name]),
            "latency_ms": {"mean": float(times.mean()), "p50": float(np.percentile(times, 50)),
                           "p95": float(np.percentile(times, 95))},
            "metrics": (None if failed else evaluate_partition(partition, np.asarray(scores[name]), artifact.threshold)),
        }
    if not any(errors.values()):
        primary = np.asarray(scores["champion"]) >= champion.threshold
        shadow = np.asarray(scores["challenger"]) >= challenger.threshold
        report["alert_agreement"] = {
            "both_alert": int((primary & shadow).sum()), "champion_only": int((primary & ~shadow).sum()),
            "challenger_only": int((~primary & shadow).sum()), "both_clear": int((~primary & ~shadow).sum()),
            "agreement_rate": float((primary == shadow).mean()),
        }
        primary_metrics = report["models"]["champion"]["metrics"]
        shadow_metrics = report["models"]["challenger"]["metrics"]
        report["challenger_minus_champion"] = {key: shadow_metrics[key] - primary_metrics[key]
                                                 for key in primary_metrics}
    return report


def comparison_failures(replay: dict) -> list[str]:
    champion = replay["models"]["champion"]["metrics"]
    challenger = replay["models"]["challenger"]["metrics"]
    if champion is None or challenger is None:
        return ["Both models must successfully score the complete evaluation cohort."]
    failures = quality_gate({"shadow": challenger})
    if challenger["average_precision"] + 1e-12 < champion["average_precision"]:
        failures.append("Challenger Average Precision is below the champion.")
    if challenger["true_positives"] < champion["true_positives"]:
        failures.append("Challenger detects fewer failures than the champion.")
    if challenger["false_positives"] > champion["false_positives"]:
        failures.append("Challenger produces more false alarms than the champion.")
    return failures


def record_comparison(client: MlflowClient, store: Path, report: dict, lineage: dict[str, str],
                      manifest: dict) -> None:
    source = report["feedback_source"]
    name = f"MachineGuard AI / shadow {source}"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (experiment.experiment_id if experiment else
                     client.create_experiment(name, artifact_location=(store / "artifacts").as_uri()))
    run = client.create_run(experiment_id, tags={**lineage, "evaluation.scope": PROTOCOL,
                            "dataset.source": source, "shadow.decision": report["decision"]},
                            run_name="champion-challenger-shadow")
    run_id = run.info.run_id
    report["run_id"] = run_id
    try:
        params = {"evaluation_snapshot_id": report["evaluation_snapshot_id"],
                  "training_snapshot_id": report["challenger"]["training_snapshot_id"],
                  "champion_version": report["champion"]["model_version"], "champion_run_id": report["champion"]["run_id"],
                  "champion_threshold": report["champion"]["decision_threshold"],
                  "challenger_version": report["challenger"]["version"], "challenger_run_id": report["challenger"]["run_id"],
                  "challenger_threshold": report["challenger"]["decision_threshold"],
                  "evaluation_review": report["evaluation_review"], "protocol": PROTOCOL}
        metrics = {"evaluation_observations": report["observations"], "evaluation_failures": report["failures"]}
        for label, result in report["replay"]["models"].items():
            metrics[f"{label}_errors"] = result["errors"]
            metrics.update({f"{label}_latency_{key}_ms": value for key, value in result["latency_ms"].items()})
            metrics.update({f"{label}_{key}": value for key, value in (result["metrics"] or {}).items()})
        metrics.update({f"alerts_{key}": value for key, value in (report["replay"]["alert_agreement"] or {}).items()})
        timestamp = time_ns() // 1_000_000
        client.log_batch(run_id, params=[Param(key, str(value)) for key, value in params.items()],
                         metrics=[Metric(key, float(value), timestamp, 0) for key, value in metrics.items()])
        client.log_dict(run_id, manifest, "evidence/evaluation-snapshot.json")
        client.log_dict(run_id, report, "evidence/shadow-evaluation.json")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")


def evaluate_shadow(snapshot_id: str, challenger_version: str, snapshot_store: Path, benchmark: Path,
                    store: Path, repository: Path, *, allow_demo: bool = False, observed_review: str | None = None) -> dict:
    manifest, rows, prediction_ids = load_snapshot_cohort(snapshot_store, snapshot_id, benchmark)
    source = manifest["qualification"]["feedback_source"]
    if source == "demo" and (not allow_demo or observed_review is not None):
        raise ValueError("Demo shadow evaluation requires --allow-demo and a demo candidate.")
    if source == "observed" and (allow_demo or not observed_review or not observed_review.strip()):
        raise ValueError("Observed shadow evaluation requires a documented independent cohort review via --observed-review.")
    lineage = source_tags(repository)
    if lineage["source.git_dirty"] != "false":
        raise ValueError("Evaluate shadow candidates from a committed, clean checkout.")

    store = store.resolve()
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        selection = resolve_champion(client)
        champion_run = client.get_run(selection.run_id)
        champion = load_serving_artifact(client, champion_run)
        if tuple(champion.pipeline.classes_) != (0, 1):
            raise ValueError("The champion pipeline has an unexpected outcome class order.")
        challenger = load_feedback_candidate(client, source, challenger_version, snapshot_store, benchmark)
    require_independent_cohort(challenger.training_rows, challenger.training_prediction_ids, rows, prediction_ids)
    data = pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])
    partition = DataPartition(data.loc[:, list(FEATURE_COLUMNS)], data[TARGET_COLUMN])
    comparison = replay_shadow(partition, champion, challenger.artifact)
    failures = comparison_failures(comparison)
    incomplete = any(result["errors"] for result in comparison["models"].values())

    with registry_lock(store):
        current_champion = ModelRegistry(client, benchmark).champion_version()
        if current_champion != selection.model_version:
            failures.append("The champion changed during replay. Evaluate against the current champion.")
            incomplete = True
        report = {"protocol": PROTOCOL, "evaluation_snapshot_id": snapshot_id, "feedback_source": source,
                  "evaluation_review": observed_review or "", "source_commit": lineage["mlflow.source.git.commit"],
                  "observations": len(partition.y), "failures": int(partition.y.sum()),
                  "champion": {**asdict(selection), "registry_model": MODEL_NAME, "decision_threshold": champion.threshold,
                               "manifest_sha256": champion_run.data.tags[MANIFEST_TAG]},
                  "challenger": challenger.identity, "champion_after": current_champion, "replay": comparison,
                  "decision": "incomplete" if incomplete else ("rejected" if failures else "eligible_for_review"),
                  "gate_failures": failures}
        record_comparison(client, store, report, lineage, manifest)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", required=True, help="Independent evaluation snapshot SHA-256")
    parser.add_argument("--challenger-version", required=True)
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--observed-review", help="Reference to the independent observed-data review")
    args = parser.parse_args()
    try:
        report = evaluate_shadow(args.snapshot_id, args.challenger_version, args.snapshot_store, args.data,
                                 args.store, args.repository, allow_demo=args.allow_demo, observed_review=args.observed_review)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["decision"] != "eligible_for_review":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
