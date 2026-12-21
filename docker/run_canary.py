"""Launch a digest-pinned canary gateway against an already healthy staging release."""

import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import closing

from run_demo import output, project_context
from run_staging import CHECK_API, check_response, prepare_release, read_history


CHAMPION_HEALTH = "import json; from urllib.request import urlopen; print(json.dumps(json.load(urlopen('http://api:8000/health', timeout=10))))"
CANARY_HEALTH = "import json; from urllib.request import urlopen; print(json.dumps(json.load(urlopen('http://127.0.0.1:8002/health', timeout=10))))"


def configuration(prepared: dict, primary: dict, percentage: int, allow_demo: bool) -> dict:
    proof = prepared["selection"]["proof"]
    champion = {"model_run_id": proof["champion"]["run_id"], "model_version": proof["champion"]["model_version"],
                "decision_threshold": proof["champion"]["decision_threshold"]}
    if primary.get("status") != "ready" or any(primary.get(key) != champion[key] for key in ("model_run_id", "model_version")):
        raise ValueError("The serving Champion does not match the approved independent evaluation.")
    challenger = {**prepared["identity"], "decision_threshold": prepared["expected"]["decision_threshold"]}
    return {"percentage": percentage, "allow_demo": allow_demo, "champion": champion, "challenger": challenger}


def launch(compose: tuple[str, ...], recorded: dict, source: str, percentage: int, allow_demo: bool) -> dict:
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
    env["MACHINEGUARD_CANARY_CONFIG"] = json.dumps(config, separators=(",", ":"))
    compose += ("--profile", "canary")
    try:
        subprocess.run((*compose, "up", "--no-deps", "--no-build", "--force-recreate", "--wait", "--wait-timeout", "120", "canary-api"),
                       check=True, env=env, stdout=sys.stderr)
        health = json.loads(output(*compose, "exec", "-T", "canary-api", "python", "-c", CANARY_HEALTH, env=env))
        if (health.get("status") != "ready" or health.get("configured_percentage") != percentage
                or health.get("challenger_enabled") != bool(percentage) or health.get("challenger") != config["challenger"]):
            raise ValueError("The canary gateway did not report the requested healthy configuration.")
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
        subprocess.run((*compose, "stop", "canary-api"), check=True, env=env)
        raise
    return health


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("demo", "observed"))
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--percentage", type=int, default=10)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        if args.source or args.allow_demo or args.percentage != 10:
            parser.error("Use --status without deployment options.")
    elif not args.source or (args.source == "demo") != args.allow_demo or not 0 <= args.percentage <= 100:
        parser.error("Select a source, explicit --allow-demo for demo, and a percentage from 0 to 100.")
    compose, demo_history, _ = project_context()
    if args.status:
        result = json.loads(output(*compose, "--profile", "canary", "exec", "-T", "canary-api", "python", "-c", CANARY_HEALTH))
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
            result = launch(compose, recorded, args.source, args.percentage, args.allow_demo)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))
