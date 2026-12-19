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
    "print(json.dumps(json.load(urlopen('http://127.0.0.1:8000/health', timeout=5))))"
)


@dataclass(frozen=True)
class Release:
    image: str
    revision: str
    run_id: str
    monitoring: bool
    model_version: str | None = None
    gate_evidence: str | None = None

    def __post_init__(self):
        if self.model_version is not None or self.gate_evidence is not None:
            if not re.fullmatch(r"[1-9][0-9]*", self.model_version or "") or not re.fullmatch(
                r"evidence/registry/[a-f0-9]{32}\.json", self.gate_evidence or ""
            ):
                raise ValueError("Invalid recorded registry model version or gate evidence.")

    def registry_selection(self) -> dict:
        return {"run_id": self.run_id, "model_version": self.model_version, "gate_evidence": self.gate_evidence}


class DeploymentError(ValueError):
    """A staged rollout failed after the stack update began."""


def release_record(release: Release, *, registry: bool = True) -> dict:
    record = asdict(release)
    if not registry or release.model_version is None:
        record.pop("model_version")
        record.pop("gate_evidence")
    return record


def output(*command: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(command, text=True, env=env).strip()


def read_history(connection: sqlite3.Connection) -> tuple[Release | None, Release | None]:
    row = connection.execute("SELECT last_healthy, previous FROM releases WHERE id = 1").fetchone()
    if not row:
        return None, None
    def load(record: str | None) -> Release | None:
        if not record:
            return None
        data = json.loads(record)
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='registry_selections'").fetchone():
            binding = connection.execute(
                "SELECT model_version, gate_evidence FROM registry_selections WHERE image = ? AND run_id = ?",
                (data["image"], data["run_id"]),
            ).fetchone()
            if binding:
                data.update(model_version=binding[0], gate_evidence=binding[1])
        return Release(**data)

    current, previous = row
    return load(current), load(previous)


def initialize_history(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS releases (id INTEGER PRIMARY KEY, last_healthy TEXT, previous TEXT)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS registry_selections (image TEXT, run_id TEXT, model_version TEXT, "
        "gate_evidence TEXT, PRIMARY KEY (image, run_id))"
    )


def write_history(
    connection: sqlite3.Connection, release: Release, current: Release | None, previous: Release | None
) -> None:
    if current and (current.image, current.run_id) != (release.image, release.run_id):
        previous = current
    for recorded in (previous, release):
        if recorded and recorded.model_version is not None:
            connection.execute(
                "INSERT OR REPLACE INTO registry_selections VALUES (?, ?, ?, ?)",
                (recorded.image, recorded.run_id, recorded.model_version, recorded.gate_evidence),
            )
        elif recorded:
            connection.execute("DELETE FROM registry_selections WHERE image = ? AND run_id = ?", (recorded.image, recorded.run_id))
    connection.execute(
        "INSERT OR REPLACE INTO releases (id, last_healthy, previous) VALUES (1, ?, ?)",
        (json.dumps(release_record(release, registry=False)), json.dumps(release_record(previous, registry=False)) if previous else None),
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
    compose: tuple[str, ...], image: str, monitoring: bool, recorded_release: Release | None, *, champion: bool = False
) -> tuple[Release, tuple[str, ...], dict[str, str]]:
    revision = output("git", "rev-parse", "--verify", "HEAD")
    required_revision = image_revision(image)
    if required_revision != revision:
        raise ValueError(f"Image revision {required_revision} requires a matching Git checkout. Found {revision}.")
    if recorded_release and recorded_release.revision != revision:
        raise ValueError("The release record and image disagree on the source revision.")

    if monitoring:
        compose += ("--profile", "monitoring")
    env = os.environ | {
        "MACHINEGUARD_IMAGE": image, "MACHINEGUARD_DEMO_RUN_ID": "",
        "MACHINEGUARD_DEMO_MODEL_VERSION": "", "MACHINEGUARD_DEMO_GATE_EVIDENCE": "",
    }
    prepare = (*compose, "run", "--rm", "--no-deps", "-T", "prepare-model", "python", "docker/prepare_model.py")
    registered = champion or (recorded_release and recorded_release.model_version is not None)
    if champion:
        stage = ("--stage-champion",)
    elif registered:
        stage = ("--stage-registered", json.dumps(recorded_release.registry_selection()))
    else:
        stage = ("--stage-run", recorded_release.run_id) if recorded_release else ("--stage",)
    staged = output(*prepare, *stage, env=env)
    if registered:
        selection = json.loads(staged)
        if set(selection) != {"run_id", "model_version", "gate_evidence"} or not selection["model_version"]:
            raise ValueError("Model preparation did not return a complete registry selection.")
        release = Release(image, revision, monitoring=monitoring, **selection)
    else:
        release = Release(image, revision, staged, monitoring)
    run_id = release.run_id
    if not re.fullmatch(r"[a-f0-9]{32}", run_id) or (recorded_release and run_id != recorded_release.run_id):
        raise ValueError("Model preparation did not return the requested verified MLflow run ID.")
    if recorded_release and release.registry_selection() != recorded_release.registry_selection():
        raise ValueError("Model preparation changed the recorded registry selection.")

    env["MACHINEGUARD_DEMO_RUN_ID"] = run_id
    env["MACHINEGUARD_DEMO_MODEL_VERSION"] = release.model_version or ""
    env["MACHINEGUARD_DEMO_GATE_EVIDENCE"] = release.gate_evidence or ""
    try:
        subprocess.run((*compose, "up", "--no-build", "--wait", "--wait-timeout", "120"), check=True, env=env)
        health = json.loads(output(*compose, "exec", "-T", "api", "python", "-c", MODEL_HEALTH_CHECK, env=env))
        if health.get("model_run_id") != run_id or health.get("model_version") != release.model_version:
            raise ValueError("The API reported a different model run or registry version.")
        activate = ("--activate-registered", json.dumps(release.registry_selection())) if registered else ("--activate-run", run_id)
        output(*prepare, *activate, env=env)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        raise DeploymentError(str(error)) from error
    return release, compose, env


def status(history: Path) -> None:
    current = previous = None
    if history.is_file():
        with closing(sqlite3.connect(history, timeout=300)) as connection:
            current, previous = read_history(connection)
    print(json.dumps({
        "last_healthy": release_record(current) if current else None,
        "previous": release_record(previous) if previous else None,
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
    if release.model_version is not None:
        print(f"Deployed registry model version {release.model_version}")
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
    parser.add_argument("--champion", action="store_true", help="Deploy the verified MLflow registry champion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Show the last healthy release and its predecessor")
    mode.add_argument("--rollback", action="store_true", help="Restore the previous healthy release")
    args = parser.parse_args()
    if bool(args.image) == bool(args.status or args.rollback) or ((args.monitoring or args.champion) and not args.image):
        parser.error("Choose an image with optional --monitoring and --champion, --status, or --rollback.")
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
        if not args.rollback and not args.champion and current and current.image == image and current.model_version:
            target = current
        try:
            release, active_compose, env = launch(compose, image, monitoring, target, champion=args.champion)
        except DeploymentError as error:
            if args.champion and current and current.image == image:
                try:
                    launch(compose, current.image, current.monitoring, current)
                except (OSError, subprocess.CalledProcessError, ValueError) as recovery_error:
                    raise ValueError(f"Registry deployment failed. Recovery also failed. {error}; {recovery_error}") from recovery_error
                raise ValueError(f"Registry deployment failed. Restored the prior healthy model. {error}") from error
            raise
        write_history(connection, release, current, previous)

    show_release(release, active_compose, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
