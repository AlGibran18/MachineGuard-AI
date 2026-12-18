"""Start a published demo or restore the previous healthy release."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path


IMAGE_REFERENCE = r"[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+@sha256:[a-f0-9]{64}"
SOURCE_LABEL = '{{index .Config.Labels "org.opencontainers.image.revision"}}'
MODEL_HEALTH_CHECK = (
    "import json; from urllib.request import urlopen; "
    "print(json.load(urlopen('http://127.0.0.1:8000/health', timeout=5))['model_run_id'])"
)


@dataclass(frozen=True)
class Release:
    image: str
    revision: str
    run_id: str
    monitoring: bool


def output(*command: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(command, text=True, env=env).strip()


def read_history(connection: sqlite3.Connection) -> tuple[Release | None, Release | None]:
    row = connection.execute("SELECT last_healthy, previous FROM releases WHERE id = 1").fetchone()
    if not row:
        return None, None
    current, previous = row
    return Release(**json.loads(current)), Release(**json.loads(previous)) if previous else None


def initialize_history(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS releases (id INTEGER PRIMARY KEY, last_healthy TEXT, previous TEXT)"
    )


def write_history(
    connection: sqlite3.Connection, release: Release, current: Release | None, previous: Release | None
) -> None:
    if current and current.image != release.image:
        previous = current
    connection.execute(
        "INSERT OR REPLACE INTO releases (id, last_healthy, previous) VALUES (1, ?, ?)",
        (json.dumps(asdict(release)), json.dumps(asdict(previous)) if previous else None),
    )


def image_revision(image: str) -> str:
    if not re.fullmatch(IMAGE_REFERENCE, image):
        raise ValueError("Provide an image reference ending in a full sha256 digest.")
    if subprocess.run(("docker", "image", "inspect", image), capture_output=True).returncode:
        subprocess.run(("docker", "pull", image), check=True)
    revision = output("docker", "image", "inspect", "--format", SOURCE_LABEL, image)
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("The image is missing a valid source revision label.")
    return revision


def launch(
    compose: tuple[str, ...], image: str, monitoring: bool, recorded_release: Release | None
) -> tuple[Release, tuple[str, ...], dict[str, str]]:
    revision = output("git", "rev-parse", "--verify", "HEAD")
    required_revision = image_revision(image)
    if required_revision != revision:
        raise ValueError(f"Image revision {required_revision} requires a matching Git checkout. Found {revision}.")
    if recorded_release and recorded_release.revision != revision:
        raise ValueError("The release record and image disagree on the source revision.")

    if monitoring:
        compose += ("--profile", "monitoring")
    env = os.environ | {"MACHINEGUARD_IMAGE": image, "MACHINEGUARD_DEMO_RUN_ID": ""}
    prepare = (*compose, "run", "--rm", "--no-deps", "-T", "prepare-model", "python", "docker/prepare_model.py")
    stage = ("--stage-run", recorded_release.run_id) if recorded_release else ("--stage",)
    run_id = output(*prepare, *stage, env=env)
    if not re.fullmatch(r"[a-f0-9]{32}", run_id) or (recorded_release and run_id != recorded_release.run_id):
        raise ValueError("Model preparation did not return the requested verified MLflow run ID.")

    env["MACHINEGUARD_DEMO_RUN_ID"] = run_id
    subprocess.run((*compose, "up", "--no-build", "--wait", "--wait-timeout", "120"), check=True, env=env)
    serving_run = output(*compose, "exec", "-T", "api", "python", "-c", MODEL_HEALTH_CHECK, env=env)
    if serving_run != run_id:
        raise ValueError(f"The API reported run {serving_run}. Expected {run_id}.")
    output(*prepare, "--activate-run", run_id, env=env)
    return Release(image, revision, run_id, monitoring), compose, env


def status(history: Path) -> None:
    current = previous = None
    if history.is_file():
        with closing(sqlite3.connect(history, timeout=300)) as connection:
            current, previous = read_history(connection)
    print(json.dumps({
        "last_healthy": asdict(current) if current else None,
        "previous": asdict(previous) if previous else None,
    }, indent=2))


def project_context() -> tuple[tuple[str, ...], Path, dict]:
    repository = Path(output("git", "rev-parse", "--show-toplevel"))
    os.chdir(repository)
    git_directory = Path(output("git", "rev-parse", "--absolute-git-dir"))
    compose = ("docker", "compose", "--file", str(repository / "compose.yaml"))
    config = json.loads(output(*compose, "config", "--format", "json"))
    history = git_directory / "machineguard-releases" / f"{config['name']}.db"
    return compose, history, config


def show_release(release: Release, compose: tuple[str, ...], env: dict[str, str]) -> None:
    print(f"Verified model run {release.run_id}")
    print(f'Dashboard  http://{output(*compose, "port", "dashboard", "8501", env=env)}')
    if release.monitoring:
        for name, service, port in (
            ("Prometheus", "prometheus", "9090"), ("Grafana", "grafana", "3000"), ("Alertmanager", "alertmanager", "9093")
        ):
            print(f'{name}  http://{output(*compose, "port", service, port, env=env)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="A registry image pinned by sha256 digest")
    parser.add_argument("--monitoring", action="store_true", help="Start the monitoring services")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Show the last healthy release and its predecessor")
    mode.add_argument("--rollback", action="store_true", help="Restore the previous healthy release")
    args = parser.parse_args()
    if bool(args.image) == bool(args.status or args.rollback) or (args.monitoring and not args.image):
        parser.error("Choose an image with optional --monitoring, --status, or --rollback.")
    if args.image and not re.fullmatch(IMAGE_REFERENCE, args.image):
        parser.error("Provide an image reference ending in a full sha256 digest.")

    compose, history, _ = project_context()
    if args.status:
        status(history)
        return

    subprocess.run(("docker", "info"), stdout=subprocess.DEVNULL, check=True)
    history.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(history, timeout=300)) as connection, connection:
        initialize_history(connection)
        connection.execute("BEGIN IMMEDIATE")
        current, previous = read_history(connection)
        target = previous if args.rollback else None
        if args.rollback and target is None:
            raise ValueError("No previous healthy release has been recorded for this Compose project.")
        image = target.image if target else args.image
        monitoring = target.monitoring if target else args.monitoring
        release, compose, env = launch(compose, image, monitoring, target)
        write_history(connection, release, current, previous)

    show_release(release, compose, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
