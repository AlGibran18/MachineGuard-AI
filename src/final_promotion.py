"""Promote an independently reviewed feedback model into source-scoped full serving."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.api.canary import CanaryConfig
from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE
from src.model_registry import registry_lock
from src.models.feedback_artifacts import load_feedback_candidate
from src.monitoring.canary_feedback import canonical_json, digest
from src.monitoring.feedback import utc_timestamp
from src.staging_deployment import (current_approval, deployment_probe, staging_identity, validate_source,
                                    verify_live_approval, verify_model_binding)
from src.track_experiment import source_tags, tracking_uri
from src.train_feedback import MODEL_NAMES
from src.verify_canary_rollout import verify_review


PRODUCTION_ALIAS = "production"
JOURNAL_NAME = "final-promotions.db"
RECOVERY_ERRORS = (OSError, ValueError, KeyError, TypeError, sqlite3.Error, MlflowException)


class FinalJournal:
    """Checksummed per-source selection history, serialized with registry operations."""

    def __init__(self, store: Path):
        self.path = store / JOURNAL_NAME

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("""CREATE TABLE IF NOT EXISTS decisions (
            sequence INTEGER PRIMARY KEY, source TEXT NOT NULL, request_id TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('pending', 'applied', 'interrupted')),
            payload TEXT NOT NULL, sha256 TEXT NOT NULL, UNIQUE(source, request_id))""")
        return connection

    def records(self, source: str) -> list[dict]:
        if not self.path.is_file():
            return []
        with closing(self.connect()) as connection:
            rows = connection.execute("SELECT * FROM decisions WHERE source=? ORDER BY sequence", (source,)).fetchall()
        records = []
        for row in rows:
            payload = json.loads(row["payload"])
            if digest(payload) != row["sha256"] or payload["source"] != source or payload["request_id"] != row["request_id"]:
                raise ValueError("A final promotion journal entry has an invalid checksum or identity.")
            records.append({**payload, "state": row["state"]})
        return records

    def begin(self, event: dict, *, recover: bool = False) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if recover:
                connection.execute("UPDATE decisions SET state='interrupted' WHERE source=? AND state='pending'", (event["source"],))
            connection.execute("INSERT INTO decisions (source, request_id, state, payload, sha256) VALUES (?, ?, 'pending', ?, ?)",
                               (event["source"], event["request_id"], canonical_json(event), digest(event)))

    def finish(self, source: str, request_id: str) -> None:
        with closing(self.connect()) as connection, connection:
            if connection.execute("UPDATE decisions SET state='applied' WHERE source=? AND request_id=? AND state='pending'",
                                  (source, request_id)).rowcount != 1:
                raise ValueError("The pending final production decision could not be finalized.")


def selection_state(records: list[dict]) -> tuple[dict | None, dict | None, dict | None]:
    applied = [event for event in records if event["state"] == "applied"]
    pending = [event for event in records if event["state"] == "pending"]
    active = None
    for event in applied:
        if event["before"] != active:
            raise ValueError("The final promotion journal selection chain is inconsistent.")
        active = event["after"]
    if len(pending) > 1 or (pending and pending[0]["before"] != active):
        raise ValueError("The final promotion journal requires recovery.")
    return active, applied[-1] if applied else None, pending[0] if pending else None


def alias_version(client, source: str) -> str | None:
    try:
        alias = client.get_registered_model(MODEL_NAMES[source]).aliases.get(PRODUCTION_ALIAS)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        alias = None
    return str(alias) if alias is not None else None


def selection_version(selection: dict | None) -> str | None:
    return selection["approval"]["proof"]["challenger"]["version"] if selection else None


def check_alias(client, source: str, selection: dict | None) -> None:
    if alias_version(client, source) != selection_version(selection):
        raise ValueError("The source production alias differs from the final promotion journal.")


def apply_alias(client, source: str, selection: dict | None) -> None:
    target = selection_version(selection)
    if alias_version(client, source) != target:
        if target is None:
            client.delete_registered_model_alias(MODEL_NAMES[source], PRODUCTION_ALIAS)
        else:
            client.set_registered_model_alias(MODEL_NAMES[source], PRODUCTION_ALIAS, target)
    check_alias(client, source, selection)


def production_identity(selection: dict) -> dict:
    return {**staging_identity(selection["approval"]), "promotion_id": selection["promotion_id"]}


def check_selection(client, source: str, selection: dict) -> None:
    config = CanaryConfig.model_validate(selection["configuration"])
    config.check_source()
    approval = selection["approval"]
    proof = approval["proof"]
    if (config.percentage != 50 or config.challenger.model_source != source
            or not re.fullmatch(r"[a-f0-9]{32}", selection["promotion_id"])
            or config.challenger.model_dump() != {**staging_identity(approval), "decision_threshold": proof["challenger"]["decision_threshold"]}
            or config.champion.model_dump() != {"model_run_id": proof["champion"]["run_id"], "model_version": proof["champion"]["model_version"],
                                               "decision_threshold": proof["champion"]["decision_threshold"]}
            or [item["reviewed_percentage"] for item in selection["evidence"]] != [10, 25, 50]
            or any(item["feedback_source"] != source or item["configuration_sha256"] != digest(
                {**config.model_dump(), "percentage": item["reviewed_percentage"]}) for item in selection["evidence"])):
        raise ValueError("The final production selection differs from the reviewed model identities or traffic sequence.")
    verify_model_binding(client, source, approval)


def verified_artifact(client, source: str, selection: dict, snapshots: Path, benchmark: Path):
    check_selection(client, source, selection)
    candidate = load_feedback_candidate(client, source, selection_version(selection), snapshots, benchmark)
    if candidate.identity != selection["approval"]["proof"]["challenger"]:
        raise ValueError("The final production artifact differs from the reviewed feedback candidate.")
    return candidate.artifact


def active_selection(client, store: Path, source: str) -> dict | None:
    selection, _, pending = selection_state(FinalJournal(store).records(source))
    if pending:
        raise ValueError("A pending final promotion must be resolved by rollback.")
    check_alias(client, source, selection)
    return selection


def verify_live_production(client, store: Path, source: str, selection: dict) -> None:
    if active_selection(client, store, source) != selection:
        raise ValueError("The pinned final production release is no longer active.")
    check_selection(client, source, selection)


def load_production_model(store: Path, snapshots: Path, benchmark: Path, source: str, *,
                          expected: dict | None = None, allow_demo: bool = False):
    validate_source(source, allow_demo)
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        selection = active_selection(client, store, source)
        if selection is None or (expected is not None and expected != selection):
            raise ValueError("A matching applied final production release is required.")
        return selection, verified_artifact(client, source, selection, snapshots, benchmark)


def verify_final_chain(database: Path, store: Path, snapshots: Path, benchmark: Path, repository: Path,
                       config: CanaryConfig, rollout_id: str, review_run_id: str, previous: list[dict], *, replay: bool) -> list[dict]:
    config.check_source()
    if config.percentage != 50 or len(previous) != 2:
        raise ValueError("Final promotion requires the complete 10%, 25%, and 50% review sequence.")
    def verify(item: dict, percentage: int, **options):
        return verify_review(database, item["run_id"], item["rollout_id"], config.model_copy(update={"percentage": percentage}),
                             store, snapshots, benchmark, repository, **options)
    reviewed = []
    for item, percentage in zip(previous, (10, 25), strict=True):
        evidence = verify(item, percentage, replay=False, historical=True,
                          previous_rollout_id=reviewed[0]["rollout_id"] if reviewed else None)
        if evidence != item:
            raise ValueError("A previous traffic review differs from the applied promotion evidence.")
        reviewed.append(evidence)
    reviewed.append(verify({"run_id": review_run_id, "rollout_id": rollout_id}, 50, replay=replay,
                           prior_rollout_ids=tuple(item["rollout_id"] for item in reviewed)))
    return reviewed


def decision_metadata(source: str, action: str, request_id: str, reviewer: str, reason: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id) or not reviewer.strip() or not reason.strip():
        raise ValueError("A valid request ID, reviewer, and reason are required.")
    return {"source": source, "action": action, "request_id": request_id, "reviewer": reviewer, "reason": reason}


def existing_request(records: list[dict], request: dict) -> dict | None:
    existing = next((event for event in records if event["request_id"] == request["request_id"]), None)
    if existing and (existing["request"] != request or existing["state"] != "applied"):
        raise ValueError("Use a new request ID for a different or unfinished final decision.")
    return existing


def promote(store: Path, snapshots: Path, benchmark: Path, repository: Path, database: Path, config: CanaryConfig,
            rollout_id: str, review_run_id: str, previous: list[dict], request_id: str, reviewer: str, reason: str) -> dict:
    source = config.challenger.model_source
    request = {**decision_metadata(source, "promote", request_id, reviewer, reason), "review_run_id": review_run_id,
               "rollout_id": rollout_id, "configuration": config.model_dump(), "previous": previous}
    journal = FinalJournal(store)
    with registry_lock(store):
        if existing := existing_request(journal.records(source), request):
            return existing
    evidence = verify_final_chain(database, store, snapshots, benchmark, repository, config, rollout_id, review_run_id, previous, replay=True)
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        records = journal.records(source)
        if existing := existing_request(records, request):
            return existing
        before, _, pending = selection_state(records)
        if pending:
            raise ValueError("A pending final promotion must be resolved by rollback.")
        check_alias(client, source, before)
        approval = current_approval(client, store, source)
        verify_live_approval(client, store, source, approval)
        if verify_final_chain(database, store, snapshots, benchmark, repository, config, rollout_id, review_run_id, previous, replay=False) != evidence:
            raise ValueError("The final rollout evidence changed during promotion.")
        selection = {"promotion_id": uuid4().hex, "approval": approval, "configuration": config.model_dump(), "evidence": evidence}
        verified_artifact(client, source, selection, snapshots, benchmark)
        event = {**request, "request": request, "before": before, "after": selection, "recorded_at": utc_timestamp()}
        journal.begin(event)
        apply_alias(client, source, selection)
        journal.finish(source, request_id)
        return {**event, "state": "applied"}


def rollback(store: Path, snapshots: Path, benchmark: Path, source: str, request_id: str, reviewer: str, reason: str,
             *, benchmark_only: bool = False) -> dict:
    request = {**decision_metadata(source, "rollback", request_id, reviewer, reason), "benchmark_only": benchmark_only}
    journal = FinalJournal(store)
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        records = journal.records(source)
        if existing := existing_request(records, request):
            return existing
        active, _, pending = selection_state(records)
        previous_promotion = next((event for event in reversed(records) if event["state"] == "applied"
                                   and event["action"] == "promote" and event["after"] == active), None)
        target = previous_promotion["before"] if previous_promotion else None
        if pending:
            target = pending["after"] if pending["action"] == "rollback" else active
        if benchmark_only:
            target = None
        fallback_reason = None
        if target:
            try:
                verified_artifact(client, source, target, snapshots, benchmark)
            except RECOVERY_ERRORS as error:
                target, fallback_reason = None, str(error)
        event = {**request, "request": request, "before": active, "after": target,
                 "fallback_reason": fallback_reason, "recorded_at": utc_timestamp()}
        journal.begin(event, recover=True)
        apply_alias(client, source, target)
        journal.finish(source, request_id)
        return {**event, "state": "applied"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "promote", "rollback", "prepare", "status"))
    parser.add_argument("--source", choices=tuple(MODEL_NAMES), required=True)
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--database", type=Path, default=Path("canary/events.sqlite3"))
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--configuration")
    parser.add_argument("--rollout-id")
    parser.add_argument("--review-run-id")
    parser.add_argument("--previous-evidence")
    parser.add_argument("--request-id")
    parser.add_argument("--reviewer")
    parser.add_argument("--reason")
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    try:
        validate_source(args.source, args.allow_demo)
        store = args.store.resolve()
        if args.action in ("verify", "promote"):
            config = CanaryConfig.model_validate_json(args.configuration)
            if config.challenger.model_source != args.source or config.allow_demo != args.allow_demo:
                raise ValueError("Final promotion source differs from the requested registry.")
            previous = json.loads(args.previous_evidence)
            if args.action == "verify":
                result = verify_final_chain(args.database, store, args.snapshot_store, args.data, args.repository,
                                            config, args.rollout_id, args.review_run_id, previous, replay=False)
            else:
                if source_tags(args.repository)["source.git_dirty"] != "false":
                    raise ValueError("Promote from a committed, clean checkout.")
                result = promote(store, args.snapshot_store, args.data, args.repository, args.database, config,
                                 args.rollout_id, args.review_run_id, previous, args.request_id, args.reviewer, args.reason)
        elif args.action == "rollback":
            result = rollback(store, args.snapshot_store, args.data, args.source, args.request_id, args.reviewer, args.reason,
                              benchmark_only=args.benchmark_only)
        elif args.action == "prepare":
            selection, artifact = load_production_model(store, args.snapshot_store, args.data, args.source, allow_demo=args.allow_demo)
            result = deployment_probe(selection, production_identity(selection), artifact)
        else:
            with registry_lock(store):
                records = FinalJournal(store).records(args.source)
                active, _, pending = selection_state(records)
                client = MlflowClient(tracking_uri=tracking_uri(store))
                result = {"source": args.source, "selection": active, "pending": pending,
                          "alias_version": alias_version(client, args.source), "decisions": records}
        print(json.dumps(result, indent=2, allow_nan=False))
    except RECOVERY_ERRORS as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
