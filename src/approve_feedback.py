"""Record human decisions and manage the source-specific approved staging alias."""

import argparse
import csv
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE
from src.model_registry import registry_lock
from src.models.feedback_artifacts import read_evidence
from src.models.shadow_evidence import evidence_digest, verify_shadow_evidence
from src.track_experiment import source_tags, tracking_uri
from src.train_feedback import MODEL_NAMES


PROTOCOL = "feedback-approval-v1"
APPROVED_ALIAS = "approved"
STATUS_TAG = "governance.status"
REQUEST_TAG = "governance.request_id"
SIGNATURE_TAG = "governance.request_sha256"
DIGEST_TAG = "governance.evidence_sha256"
REQUEST_FIELDS = ("source", "action", "request_id", "reviewer", "reason", "shadow_run_id")


def alias_version(client: MlflowClient, source: str) -> str | None:
    try:
        registered = client.get_registered_model(MODEL_NAMES[source])
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None
    version = registered.aliases.get(APPROVED_ALIAS)
    return str(version) if version is not None else None


def selected_version(selection: dict | None) -> str | None:
    return selection["proof"]["challenger"]["version"] if selection else None


def governance_experiment(client: MlflowClient, store: Path, source: str, *, create: bool) -> str | None:
    name = f"MachineGuard AI / approvals {source}"
    experiment = client.get_experiment_by_name(name)
    if experiment:
        return experiment.experiment_id
    if create:
        return client.create_experiment(name, artifact_location=(store / "artifacts").as_uri())
    return None


def journal(client: MlflowClient, experiment_id: str | None, source: str):
    """Read the completed decision chain and any durably recorded but unapplied operation."""
    attempts, events, pending = [], [], []
    if experiment_id is None:
        return attempts, events, None
    token = None
    while True:
        page = client.search_runs([experiment_id], max_results=1000, page_token=token)
        attempts.extend(page)
        token = page.token
        if not token:
            break
    for run in attempts:
        if run.data.tags.get("governance.protocol") != PROTOCOL:
            continue
        if run.info.status != "FINISHED" or run.data.tags.get(STATUS_TAG) == "aborted":
            continue
        with TemporaryDirectory(prefix="approval-event-") as staging:
            event = read_evidence(client, run.info.run_id, "approval-decision", staging)
        if (event.get("run_id") != run.info.run_id or event.get("protocol") != PROTOCOL
                or event.get("source") != source or event.get("request_id") != run.data.tags.get(REQUEST_TAG)
                or run.data.tags.get("governance.source") != source
                or evidence_digest({key: event.get(key) for key in REQUEST_FIELDS}) != run.data.tags.get(SIGNATURE_TAG)
                or evidence_digest(event) != run.data.tags.get(DIGEST_TAG)):
            raise ValueError("An approval journal entry differs from its recorded identity or checksum.")
        if run.data.tags.get(STATUS_TAG) == "applied":
            events.append(event)
        elif run.data.tags.get(STATUS_TAG) == "pending":
            pending.append(event)
        else:
            raise ValueError("An approval journal entry has an invalid state.")
    events.sort(key=lambda event: event["sequence"])
    if len(pending) > 1:
        raise ValueError("Multiple unapplied approval operations require journal repair.")
    previous, selection = None, None
    for sequence, event in enumerate([*events, *pending], start=1):
        if event["sequence"] != sequence or event["previous_event"] != previous or event["before"] != selection:
            raise ValueError("The approval journal decision chain is inconsistent.")
        previous, selection = event["run_id"], event["after"]
    return attempts, events, pending[0] if pending else None


def validate_alias(client: MlflowClient, source: str, selection: dict | None) -> None:
    if alias_version(client, source) != selected_version(selection):
        raise ValueError("The approved registry alias differs from the applied approval journal.")


def reverify_selection(client: MlflowClient, source: str, selection: dict,
                       snapshots: Path, benchmark: Path) -> None:
    proof = verify_shadow_evidence(client, source, selection["proof"]["shadow_run_id"], snapshots, benchmark)
    if proof != selection["proof"] or proof["decision"] != "eligible_for_review":
        raise ValueError("The approved selection no longer has matching eligible shadow evidence.")


def apply_event(client: MlflowClient, event: dict, snapshots: Path, benchmark: Path, *, retry: bool) -> dict:
    source, run_id = event["source"], event["run_id"]
    before, after = selected_version(event["before"]), selected_version(event["after"])
    actual = alias_version(client, source)
    if actual not in (before, after):
        raise ValueError("The registry alias changed outside the pending approval operation.")
    # If a prior attempt already moved the alias, only the journal completion remains.
    if actual == before and retry and event["action"] in ("approve", "rollback"):
        try:
            reverify_selection(client, source, event["after"], snapshots, benchmark)
        except ValueError:
            client.set_tag(run_id, STATUS_TAG, "aborted")
            raise
    if actual != after:
        if after is None:
            client.delete_registered_model_alias(MODEL_NAMES[source], APPROVED_ALIAS)
        else:
            client.set_registered_model_alias(MODEL_NAMES[source], APPROVED_ALIAS, after)
    validate_alias(client, source, event["after"])
    client.set_tag(run_id, STATUS_TAG, "applied")
    return event


def execute_decision(store: Path, snapshots: Path, benchmark: Path, repository: Path, source: str,
                     action: str, request_id: str, reviewer: str, reason: str, shadow_run_id: str | None = None) -> dict:
    if source not in MODEL_NAMES or action not in ("approve", "reject", "revoke", "rollback"):
        raise ValueError("Choose a valid feedback source and approval action.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", request_id):
        raise ValueError("Choose a request ID containing 1–80 letters, digits, dots, dashes or underscores.")
    reviewer, reason = reviewer.strip(), reason.strip()
    if not reviewer or not reason or len(reviewer) > 200 or len(reason) > 2000:
        raise ValueError("A reviewer and reason are required (up to 200 and 2,000 characters respectively).")
    if (action in ("approve", "reject")) != bool(shadow_run_id):
        raise ValueError("Approve and reject require a shadow run ID; revoke and rollback use the active journal.")
    lineage = source_tags(repository)
    if lineage["source.git_dirty"] != "false":
        raise ValueError("Run approval decisions from a committed, clean checkout.")
    request = {"source": source, "action": action, "request_id": request_id, "reviewer": reviewer,
               "reason": reason, "shadow_run_id": shadow_run_id}
    signature = evidence_digest(request)
    store = store.resolve()
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        experiment_id = governance_experiment(client, store, source, create=True)
        attempts, history, pending = journal(client, experiment_id, source)
        matching = [run for run in attempts if run.data.tags.get(REQUEST_TAG) == request_id]
        if any(run.data.tags.get(SIGNATURE_TAG) != signature for run in matching):
            raise ValueError("Use a new request ID for a different approval decision.")
        completed = next((event for event in history if event["request_id"] == request_id), None)
        if completed:
            return completed
        if pending:
            if pending["request_id"] != request_id:
                raise ValueError("Retry the pending approval request before recording another decision.")
            return apply_event(client, pending, snapshots, benchmark, retry=True)
        if any(run.data.tags.get(STATUS_TAG) == "aborted" for run in matching):
            raise ValueError("This request was aborted. Review current evidence and use a new request ID.")
        before = history[-1]["after"] if history else None
        validate_alias(client, source, before)
        for attempt in attempts:
            if attempt.info.status == "RUNNING" and attempt.data.tags.get("governance.protocol") == PROTOCOL:
                client.set_terminated(attempt.info.run_id, status="FAILED")

        proof = None
        after = before
        if action in ("approve", "reject"):
            proof = verify_shadow_evidence(client, source, shadow_run_id, snapshots, benchmark)
            if action == "approve" and proof["decision"] != "eligible_for_review":
                raise ValueError("The challenger did not pass the independent shadow quality gate.")
            if action == "reject" and selected_version(before) == proof["challenger"]["version"]:
                raise ValueError("Use revoke to withdraw the active approved selection.")
        elif action == "revoke":
            if before is None:
                raise ValueError("There is no approved selection to revoke.")
            after = None
        else:
            last_change = next((event for event in reversed(history) if event["before"] != event["after"]), None)
            if last_change is None or last_change["before"] is None:
                raise ValueError("There is no previous approved selection to restore.")
            after = last_change["before"]
            reverify_selection(client, source, after, snapshots, benchmark)
            proof = after["proof"]

        run = client.create_run(experiment_id, tags={**lineage, "governance.protocol": PROTOCOL,
                                "governance.source": source, REQUEST_TAG: request_id,
                                SIGNATURE_TAG: signature, STATUS_TAG: "pending"}, run_name=f"feedback-{action}")
        run_id = run.info.run_id
        if action == "approve":
            after = {"approval_run_id": run_id, "proof": proof}
        event = {**request, "protocol": PROTOCOL, "run_id": run_id, "sequence": len(history) + 1,
                 "previous_event": history[-1]["run_id"] if history else None, "before": before, "after": after,
                 "proof": proof, "source_commit": lineage["mlflow.source.git.commit"],
                 "recorded_at": datetime.now(timezone.utc).isoformat()}
        try:
            client.log_param(run_id, "action", action)
            client.log_param(run_id, "reviewer", reviewer)
            client.log_param(run_id, "approved_version", selected_version(after) or "")
            client.log_dict(run_id, event, "evidence/approval-decision.json")
            client.set_tag(run_id, DIGEST_TAG, evidence_digest(event))
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
        return apply_event(client, event, snapshots, benchmark, retry=False)


def approval_status(store: Path, source: str, snapshots: Path, benchmark: Path, *, stage: bool = False) -> dict:
    store = store.resolve()
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        experiment_id = governance_experiment(client, store, source, create=False)
        _, history, pending = journal(client, experiment_id, source)
        selection = history[-1]["after"] if history else None
        actual = alias_version(client, source)
        status = {"source": source, "registry_model": MODEL_NAMES[source], "alias": APPROVED_ALIAS,
                  "alias_version": actual, "selection": selection, "pending_request": pending["request_id"] if pending else None,
                  "alias_consistent": actual == selected_version(selection), "decisions": history}
        if stage:
            if pending or selection is None:
                raise ValueError("A completed approved selection is required for staging.")
            validate_alias(client, source, selection)
            reverify_selection(client, source, selection, snapshots, benchmark)
            status["staging_status"] = "ready_for_staging"
        return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=tuple(MODEL_NAMES), required=True)
    parser.add_argument("--allow-demo", action="store_true", help="Operate only on the isolated demo registry")
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("approve", "reject", "revoke", "rollback"):
        command = commands.add_parser(action)
        command.add_argument("--request-id", required=True)
        command.add_argument("--reviewer", required=True)
        command.add_argument("--reason", required=True)
        if action in ("approve", "reject"):
            command.add_argument("--shadow-run-id", required=True)
    commands.add_parser("status")
    commands.add_parser("stage")
    args = parser.parse_args()
    if (args.source == "demo") != args.allow_demo:
        parser.error("Use --allow-demo only with the isolated demo source.")
    try:
        if args.action in ("status", "stage"):
            result = approval_status(args.store, args.source, args.snapshot_store, args.data, stage=args.action == "stage")
        else:
            result = execute_decision(args.store, args.snapshot_store, args.data, args.repository, args.source,
                                      args.action, args.request_id, args.reviewer, args.reason,
                                      getattr(args, "shadow_run_id", None))
    except (OSError, ValueError, KeyError, TypeError, csv.Error, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
