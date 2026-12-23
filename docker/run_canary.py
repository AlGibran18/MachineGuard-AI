"""Launch a digest-pinned canary gateway against an already healthy staging release."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from uuid import uuid4

from canary_rollout import RolloutJournal
from run_demo import MODEL_HEALTH_CHECK, image_revision, output, project_context
from run_staging import CHECK_API, check_response, prepare_release, read_history


CHAMPION_HEALTH = "import json; from urllib.request import urlopen; print(json.dumps(json.load(urlopen('http://api:8000/health', timeout=10))))"
CANARY_HEALTH = "import json; from urllib.request import urlopen; print(json.dumps(json.load(urlopen('http://127.0.0.1:8002/health', timeout=10))))"
TRAFFIC_STEPS = {10: 25, 25: 50}
REQUEST_ID = r"[A-Za-z0-9._:-]{1,128}"
LAUNCH_ERRORS = (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, sqlite3.Error)


def configuration(prepared: dict, primary: dict, percentage: int, allow_demo: bool) -> dict:
    proof = prepared["selection"]["proof"]
    champion = {"model_run_id": proof["champion"]["run_id"], "model_version": proof["champion"]["model_version"],
                "decision_threshold": proof["champion"]["decision_threshold"]}
    if primary.get("status") != "ready" or any(primary.get(key) != champion[key] for key in ("model_run_id", "model_version")):
        raise ValueError("The serving Champion does not match the approved independent evaluation.")
    challenger = {**prepared["identity"], "decision_threshold": prepared["expected"]["decision_threshold"]}
    return {"percentage": percentage, "allow_demo": allow_demo, "champion": champion, "challenger": challenger}


def prepare_config(compose: tuple[str, ...], recorded: dict, source: str, percentage: int, allow_demo: bool):
    if recorded["source"] != source:
        raise ValueError("The healthy staging release belongs to a different feedback source.")
    if not 0 <= percentage <= 100:
        raise ValueError("Canary percentage must be between 0 and 100.")
    prepared, env, compose, _ = prepare_release(compose, recorded["image"], source, allow_demo, recorded)
    actual = json.loads(output(*compose, "exec", "-T", "staging-api", "python", "-c", CHECK_API,
                               json.dumps(prepared["probe"]), env=env))
    check_response(prepared, actual)
    primary = json.loads(output(*compose, "exec", "-T", "staging-api", "python", "-c", CHAMPION_HEALTH, env=env))
    config = configuration(prepared, primary, percentage, allow_demo)
    return compose, env, config


def gateway_health(compose: tuple[str, ...], env: dict | None = None) -> dict:
    return json.loads(output(*compose, "--profile", "canary", "exec", "-T", "canary-api", "python", "-c", CANARY_HEALTH, env=env))


def check_gateway(health: dict, config: dict) -> None:
    if (health.get("status") != "ready" or health.get("configured_percentage") != config["percentage"]
            or health.get("challenger_enabled") != bool(config["percentage"]) or health.get("disabled_reason") is not None
            or health.get("challenger") != config["challenger"]
            or any(health.get("champion", {}).get(key) != config["champion"][key] for key in ("model_run_id", "model_version"))
            or not re.fullmatch(r"[a-f0-9]{32}", health.get("rollout_id") or "")):
        raise ValueError("The canary gateway did not report the requested healthy configuration.")


def stop_gateway(compose: tuple[str, ...], env: dict | None = None) -> None:
    subprocess.run((*compose, "--profile", "canary", "stop", "canary-api"), check=True, env=env, stdout=sys.stderr)


def launch_config(compose: tuple[str, ...], env: dict, config: dict) -> dict:
    env["MACHINEGUARD_CANARY_CONFIG"] = json.dumps(config, separators=(",", ":"))
    try:
        subprocess.run((*compose, "--profile", "canary", "up", "--no-deps", "--no-build", "--force-recreate", "--wait", "--wait-timeout", "120", "canary-api"),
                       check=True, env=env, stdout=sys.stderr)
        health = gateway_health(compose, env)
        check_gateway(health, config)
    except LAUNCH_ERRORS:
        stop_gateway(compose, env)
        raise
    return health


def champion_only(compose: tuple[str, ...], recorded: dict, source: str, allow_demo: bool) -> dict:
    """Disable Challenger traffic even if the staging approval is stale or revoked."""
    if recorded["source"] != source or (source == "demo") != allow_demo:
        raise ValueError("The rollback source does not match the recorded staging release.")
    image = recorded["image"]
    if output("git", "rev-parse", "--verify", "HEAD") != recorded["revision"] or image_revision(image) != recorded["revision"]:
        raise ValueError("Restore the matching checkout and image before launching a Champion-only gateway.")
    env = os.environ | {"MACHINEGUARD_IMAGE": image}
    proof = recorded["selection"]["proof"]
    prepared = {"selection": recorded["selection"], "identity": recorded["identity"],
                "expected": {"decision_threshold": proof["challenger"]["decision_threshold"]}}
    primary = json.loads(output(*compose, "exec", "-T", "api", "python", "-c", MODEL_HEALTH_CHECK, env=env))
    config = configuration(prepared, primary, 0, allow_demo)
    return launch_config(compose, env, config)


def verify_evidence(compose: tuple[str, ...], env: dict, config: dict, rollout_id: str, review_run_id: str,
                    previous_rollout_id: str | None, *, replay: bool) -> dict:
    command = (*compose, "run", "--rm", "--no-deps", "-T", "prepare-model", "python", "-m", "src.verify_canary_rollout",
               "--database", "/state/canary/events.sqlite3", "--store", "/state/mlruns",
               "--snapshot-store", "/state/feedback/snapshots", "--data", "/workspace/data/raw/ai4i2020.csv",
               "--repository", "/workspace", "--rollout-id", rollout_id, "--review-run-id", review_run_id,
               "--configuration", json.dumps(config))
    if previous_rollout_id:
        command += ("--previous-rollout-id", previous_rollout_id)
    if replay:
        command += ("--replay",)
    return json.loads(output(*command, env=env))


def previous_stage(journal: RolloutJournal, health: dict, target: int) -> str | None:
    current = health.get("configured_percentage")
    applied = journal.latest_applied()
    if (TRAFFIC_STEPS.get(current) != target or not applied
            or applied["result"].get("health", {}).get("rollout_id") != health.get("rollout_id")):
        raise ValueError("Advance one managed traffic step at a time: 10% to 25%, then 25% to 50%.")
    if current == 25:
        if applied["request"]["action"] != "advance" or applied["request"]["percentage"] != 25:
            raise ValueError("The 25% rollout lacks an applied traffic promotion audit entry.")
        return applied["result"]["evidence"]["rollout_id"]
    return None


def change_traffic(compose: tuple[str, ...], recorded: dict, journal: RolloutJournal, request_id: str, request: dict) -> dict:
    source, percentage, action = request["source"], request["percentage"], request["action"]
    allow_demo = request["allow_demo"]
    if (source not in ("demo", "observed") or (source == "demo") != allow_demo
            or action not in ("start", "advance", "rollback")
            or (action == "start" and not 0 <= percentage <= 10)
            or (action == "advance" and percentage not in TRAFFIC_STEPS.values())
            or (action == "rollback" and percentage != 0)):
        raise ValueError("The requested traffic change violates the controlled rollout policy.")
    prior = journal.begin(request_id, request)
    if prior is not None:
        return prior
    result = {"action": action, "request_id": request_id}
    changing = False
    try:
        if recorded["source"] != source:
            raise ValueError("The staging release belongs to a different feedback source.")
        if action == "rollback":
            changing = True
            result["health"] = champion_only(compose, recorded, source, allow_demo)
        elif action == "start":
            stack, env, config = prepare_config(compose, recorded, source, percentage, allow_demo)
            changing = True
            result["health"] = launch_config(stack, env, config)
        else:
            health = gateway_health(compose)
            previous = previous_stage(journal, health, percentage)
            result["previous_health"] = health
            stack, env, config = prepare_config(compose, recorded, source, percentage, allow_demo)
            current_config = {**config, "percentage": health["configured_percentage"]}
            check_gateway(health, current_config)
            evidence = verify_evidence(stack, env, current_config, health["rollout_id"], request["review_run_id"], previous, replay=False)
            live = gateway_health(stack, env)
            check_gateway(live, current_config)
            if live["rollout_id"] != health["rollout_id"]:
                raise ValueError("The active gateway restarted during rollout verification.")
            result["evidence"] = evidence
            # Drain the old gateway before replaying. Any newly recorded attempt or label invalidates the review.
            changing = True
            stop_gateway(stack, env)
            repeated = verify_evidence(stack, env, current_config, health["rollout_id"], request["review_run_id"], previous, replay=True)
            if repeated != evidence:
                raise ValueError("The rollout evidence changed during traffic promotion.")
            result["health"] = launch_config(stack, env, config)
            if result["health"]["rollout_id"] == health["rollout_id"]:
                raise ValueError("A traffic promotion must open a fresh rollout journal cohort.")
    except LAUNCH_ERRORS as error:
        result["error"] = str(error)
        state = "rejected" if not changing else "failed"
        if changing:
            try:
                result["recovery_health"] = champion_only(compose, recorded, source, allow_demo)
                state = "rolled_back"
            except LAUNCH_ERRORS as recovery_error:
                result["recovery_error"] = str(recovery_error)
                try:
                    stop_gateway(compose)
                except LAUNCH_ERRORS as stop_error:
                    result["stop_error"] = str(stop_error)
        journal.finish(request_id, state, result)
        raise ValueError(f"Traffic change {state}. Inspect the rollout history. {error}") from error
    try:
        journal.finish(request_id, "applied", result)
    except LAUNCH_ERRORS:
        # Never leave newly increased traffic running after a failed audit commit.
        try:
            champion_only(compose, recorded, source, allow_demo)
        except LAUNCH_ERRORS:
            stop_gateway(compose)
        raise
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("demo", "observed"))
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--percentage", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    parser.add_argument("--review-run-id")
    parser.add_argument("--request-id")
    parser.add_argument("--reviewer")
    parser.add_argument("--reason")
    args = parser.parse_args()
    metadata = (args.review_run_id, args.request_id, args.reviewer, args.reason)
    if args.status or args.history:
        if args.source or args.allow_demo or args.percentage is not None or any(metadata):
            parser.error("Use --status or --history without deployment options.")
    elif not args.source or (args.source == "demo") != args.allow_demo:
        parser.error("Select a source and explicit --allow-demo for demo.")
    percentage = 10 if args.percentage is None else args.percentage
    if args.rollback:
        if args.percentage is not None or args.review_run_id:
            parser.error("Rollback sets the Challenger percentage to zero without an advance review.")
        action, percentage = "rollback", 0
    elif percentage in TRAFFIC_STEPS.values():
        action = "advance"
        if not args.review_run_id or not re.fullmatch(r"[a-f0-9]{32}", args.review_run_id):
            parser.error("Traffic promotion requires a completed MLflow --review-run-id.")
    else:
        action = "start"
        if not 0 <= percentage <= 10 or args.review_run_id:
            parser.error("Start at 0–10%; controlled promotions advance to 25% and 50%.")
    if action in ("advance", "rollback") and not all(value and value.strip() for value in (args.request_id, args.reviewer, args.reason)):
        parser.error("Provide a --request-id, --reviewer and --reason for the traffic change.")
    if args.request_id and not re.fullmatch(REQUEST_ID, args.request_id):
        parser.error("Invalid request ID.")
    compose, demo_history, _ = project_context()
    journal = RolloutJournal(demo_history.parent.parent / "machineguard-canary" / demo_history.name)
    if args.status:
        result = gateway_health(compose)
    elif args.history:
        result = {"items": journal.history()}
    else:
        history = demo_history.parent.parent / "machineguard-staging" / demo_history.name
        if not history.is_file():
            raise ValueError("Deploy and verify an approved staging release before starting canary traffic.")
        with closing(sqlite3.connect(history, timeout=300)) as connection:
            # Serialize with staging rollouts so the pinned release cannot change during launch.
            connection.execute("BEGIN IMMEDIATE")
            recorded, _ = read_history(connection)
            if recorded is None:
                raise ValueError("No healthy staging release is recorded.")
            request = {"action": action, "source": args.source, "allow_demo": args.allow_demo, "percentage": percentage,
                       "review_run_id": args.review_run_id, "reviewer": args.reviewer, "reason": args.reason}
            applied = change_traffic(compose, recorded, journal, args.request_id or uuid4().hex, request)
            result = {**applied["health"], "traffic_change": {key: value for key, value in applied.items() if key != "health"}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))
