"""Verify a completed rollout review against the current canary journal and approval."""

import argparse
import json
import re
from pathlib import Path
from time import time

from mlflow import MlflowClient

from src.api.canary import CanaryConfig, RUN_ID
from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE
from src.evaluate_canary import PROTOCOL, evaluate_rollout
from src.monitoring.canary_feedback import CanaryFeedbackStore, digest
from src.track_experiment import tracking_uri


MAX_REVIEW_AGE_MS = 24 * 60 * 60 * 1000
EVIDENCE = "evidence/canary-rollout-review.json"


def verify_review(database: Path, run_id: str, rollout_id: str, config: CanaryConfig, store: Path,
                  snapshots: Path, benchmark: Path, repository: Path, *, replay: bool,
                  previous_rollout_id: str | None = None, prior_rollout_ids: tuple[str, ...] = (),
                  historical: bool = False) -> dict:
    if not re.fullmatch(RUN_ID, run_id) or not re.fullmatch(RUN_ID, rollout_id):
        raise ValueError("Use valid MLflow review and active rollout IDs.")
    config.check_source()
    source = config.challenger.model_source
    client = MlflowClient(tracking_uri=tracking_uri(store.resolve()))
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    age = int(time() * 1000) - (run.info.end_time or 0)
    if (run.info.status != "FINISHED" or age < 0 or (not historical and age > MAX_REVIEW_AGE_MS)
            or experiment.name != f"MachineGuard AI / canary outcome {source}"
            or run.data.tags.get("evaluation.scope") != PROTOCOL
            or run.data.tags.get("canary.decision") != "advance_rollout_review"):
        raise ValueError("A successful canary advance review from the last 24 hours is required.")
    with open(client.download_artifacts(run_id, EVIDENCE), encoding="utf-8") as file:
        report = json.load(file)
    if (report.get("run_id") != run_id or report.get("protocol") != PROTOCOL
            or report.get("decision") != "advance_rollout_review" or report.get("approval_valid") is not True
            or report.get("rollout_id") != rollout_id or report.get("feedback_source") != source
            or report.get("configuration") != config.model_dump()):
        raise ValueError("The review differs from the active rollout, configuration or source.")
    for key in ("rollout_id", "configuration_sha256", "snapshot_sha256", "feedback_source", "observed_review", "decision"):
        if run.data.params.get(key) != report.get(key):
            raise ValueError("The review artifact differs from its recorded MLflow parameters.")
    journal = CanaryFeedbackStore(database)
    rollout, events = journal.snapshot(rollout_id)
    if (rollout["configuration"] != config.model_dump()
            or rollout["configuration_sha256"] != report["configuration_sha256"]
            or digest({"rollout": rollout, "events": events}) != report["snapshot_sha256"]):
        raise ValueError("Canary outcomes changed after review. Evaluate the current cohort again.")
    earlier = (previous_rollout_id,) if previous_rollout_id else prior_rollout_ids
    for old_id, percentage in zip(earlier, (10, 25)):
        previous, previous_events = journal.snapshot(old_id)
        if (previous["source"] != source or old_id == rollout_id
                or previous["configuration"] != {**config.model_dump(), "percentage": percentage}):
            raise ValueError("The prior traffic stage does not belong to this rollout sequence.")
        for key in ("request_id", "predictor_sha256"):
            if {event[key] for event in events} & {event[key] for event in previous_events}:
                raise ValueError("A new traffic stage requires independent requests and predictor groups.")
    if replay:
        current = evaluate_rollout(database, rollout_id, store, snapshots, benchmark, repository,
                                   allow_demo=config.allow_demo, observed_review=report["observed_review"] or None,
                                   record=False)
        if current != {key: value for key, value in report.items() if key != "run_id"}:
            raise ValueError("The replayed rollout evidence or current approval differs from the advance review.")
    return {"run_id": run_id, "rollout_id": rollout_id, "configuration_sha256": report["configuration_sha256"],
            "snapshot_sha256": report["snapshot_sha256"], "review_sha256": digest(report),
            "feedback_source": source, "reviewed_percentage": config.percentage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-run-id", required=True)
    parser.add_argument("--rollout-id", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--database", type=Path, default=Path("canary/events.sqlite3"))
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--previous-rollout-id")
    args = parser.parse_args()
    result = verify_review(args.database, args.review_run_id, args.rollout_id,
                           CanaryConfig.model_validate_json(args.configuration), args.store, args.snapshot_store,
                           args.data, args.repository, replay=args.replay, previous_rollout_id=args.previous_rollout_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
