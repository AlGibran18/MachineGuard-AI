"""Deploy or restore a verified approved feedback model on the isolated Compose staging API."""

import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from run_demo import DeploymentError, image_revision, output, project_context


# Runs in the access-keys service, because the staging API never holds a readable key.
CHECK_API = """
import json, sys
from urllib.request import Request, urlopen
from src.access_keys import client_headers
base = 'http://staging-api:8001'
with urlopen(base + '/health', timeout=10) as response:
    health = json.load(response)
request = Request(base + '/predict', data=sys.argv[1].encode(), headers={'Content-Type': 'application/json', **client_headers()})
with urlopen(request, timeout=10) as response:
    prediction = json.load(response)
print(json.dumps({'health': health, 'prediction': prediction}))
"""


def probe_api(compose: tuple[str, ...], check: str, probe: dict, env: dict) -> dict:
    return json.loads(output(*compose, "run", "--rm", "--no-deps", "-T", "--entrypoint", "python", "access-keys", "-c", check,
                             json.dumps(probe), env=env))


def check_response(prepared: dict, actual: dict) -> None:
    identity, expected = prepared["identity"], prepared["expected"]
    health, prediction = actual["health"], actual["prediction"]
    if health.get("status") != "ready" or any(health.get(key) != value or prediction.get(key) != value
                                                for key, value in identity.items()):
        raise ValueError("The staging API reported different approval or model identities.")
    if (prediction.get("alert") != expected["alert"] or prediction.get("decision_threshold") != expected["decision_threshold"]
            or not math.isclose(prediction["failure_probability"], expected["failure_probability"], rel_tol=1e-6, abs_tol=1e-8)):
        raise ValueError("The staging API prediction differs from the verified artifact probe.")


def prepare_release(compose: tuple[str, ...], image: str, source: str, allow_demo: bool, recorded: dict | None = None):
    if source not in ("demo", "observed") or (source == "demo") != allow_demo:
        raise ValueError("Use --allow-demo only for an isolated demo staging deployment.")
    revision = output("git", "rev-parse", "--verify", "HEAD")
    required = image_revision(image)
    if revision != required or (recorded and recorded["revision"] != revision):
        raise ValueError(f"Image revision {required} requires a matching Git checkout. Found {revision}.")
    env = os.environ | {"MACHINEGUARD_IMAGE": image, "MACHINEGUARD_STAGING_SOURCE": source,
                        "MACHINEGUARD_STAGING_ALLOW_DEMO": "1" if allow_demo else "0", "MACHINEGUARD_STAGING_SELECTION": ""}
    compose += ("--profile", "staging")
    command = (*compose, "run", "--rm", "--no-deps", "-T", "prepare-model", "python", "-m", "src.staging_deployment",
               "--store", "/state/mlruns", "--snapshot-store", "/state/feedback/snapshots", "--data", "/workspace/data/raw/ai4i2020.csv",
               "--source", source)
    if allow_demo:
        command += ("--allow-demo",)
    if recorded:
        command += ("--selection", json.dumps(recorded["selection"]))
    prepared = json.loads(output(*command, env=env))
    if prepared["identity"]["model_source"] != source or (recorded and prepared["selection"] != recorded["selection"]):
        raise ValueError("Model preparation returned a different staging selection.")
    return prepared, env, compose, revision


def launch(compose: tuple[str, ...], image: str, source: str, allow_demo: bool, recorded: dict | None = None) -> dict:
    prepared, env, compose, revision = prepare_release(compose, image, source, allow_demo, recorded)
    env["MACHINEGUARD_STAGING_SELECTION"] = json.dumps(prepared["selection"], separators=(",", ":"))
    try:
        subprocess.run((*compose, "up", "--no-build", "--no-deps", "--wait", "--wait-timeout", "180", "staging-api"),
                       check=True, env=env, stdout=sys.stderr)
        actual = probe_api(compose, CHECK_API, prepared["probe"], env)
        check_response(prepared, actual)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        raise DeploymentError(str(error)) from error
    return {"image": image, "revision": revision, "source": source, "selection": prepared["selection"],
            "identity": prepared["identity"]}


def read_history(connection: sqlite3.Connection) -> tuple[dict | None, dict | None]:
    connection.execute("CREATE TABLE IF NOT EXISTS releases (id INTEGER PRIMARY KEY, last_healthy TEXT, previous TEXT)")
    row = connection.execute("SELECT last_healthy, previous FROM releases WHERE id = 1").fetchone()
    return tuple(json.loads(value) if value else None for value in row) if row else (None, None)


def write_history(connection: sqlite3.Connection, release: dict, current: dict | None, previous: dict | None) -> None:
    if current and (current["image"], current["selection"]) != (release["image"], release["selection"]):
        previous = current
    connection.execute("INSERT OR REPLACE INTO releases VALUES (1, ?, ?)",
                       (json.dumps(release), json.dumps(previous) if previous else None))


def deploy(compose: tuple[str, ...], history: Path, image: str | None, source: str | None,
           allow_demo: bool, *, rollback: bool) -> dict:
    history.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(history, timeout=300)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current, previous = read_history(connection)
        target = previous if rollback else None
        if rollback and target is None:
            raise ValueError("No previous healthy staging release is recorded for this Compose project.")
        try:
            release = launch(compose, target["image"] if target else image, target["source"] if target else source,
                             allow_demo, target)
        except DeploymentError as error:
            # A previous rollout can only be restored while its exact approval is valid.
            if current:
                try:
                    launch(compose, current["image"], current["source"], current["source"] == "demo", current)
                except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
                    pass
                else:
                    raise ValueError(f"Staging rollout failed; restored the previous healthy approved model. {error}") from error
            subprocess.run((*compose, "--profile", "staging", "stop", "staging-api"), check=True)
            raise ValueError(f"Staging rollout failed; staging was stopped. Reverify approval before restoring a release. {error}") from error
        write_history(connection, release, current, previous)
        return release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Published image pinned by sha256 digest")
    parser.add_argument("--source", choices=("demo", "observed"))
    parser.add_argument("--allow-demo", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rollback", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if bool(args.image) == bool(args.rollback or args.status) or bool(args.source) != bool(args.image):
        parser.error("Choose an image and source, --rollback, or --status.")
    compose, demo_history, _ = project_context()
    history = demo_history.parent.parent / "machineguard-staging" / demo_history.name
    if args.status:
        current = previous = None
        if history.is_file():
            with closing(sqlite3.connect(history)) as connection:
                current, previous = read_history(connection)
        print(json.dumps({"last_healthy": current, "previous": previous}, indent=2))
        return
    subprocess.run(("docker", "info"), stdout=subprocess.DEVNULL, check=True)
    release = deploy(compose, history, args.image, args.source, args.allow_demo, rollback=args.rollback)
    print(json.dumps(release, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))
