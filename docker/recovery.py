"""Create or restore an integrity-checked MachineGuard release backup."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from run_demo import (
    IMAGE_REFERENCE,
    Release,
    image_revision,
    initialize_history,
    launch,
    output,
    project_context,
    read_history,
    release_record,
    show_release,
    write_history,
)


PAYLOADS = ("history.json", "model-state.tar.gz")
MANIFEST = "manifest.json"


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def parse_history(data: dict) -> tuple[Release, Release | None]:
    def parse_release(record: dict) -> Release:
        try:
            release = Release(**record)
            valid = (
                re.fullmatch(IMAGE_REFERENCE, release.image)
                and re.fullmatch(r"[a-f0-9]{40}", release.revision)
                and re.fullmatch(r"[a-f0-9]{32}", release.run_id)
                and isinstance(release.monitoring, bool)
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Invalid release in backup history.")
        return release

    if not isinstance(data, dict) or set(data) != {"last_healthy", "previous"}:
        raise ValueError("Invalid backup history.")
    current = parse_release(data["last_healthy"])
    previous = parse_release(data["previous"]) if data["previous"] is not None else None
    return current, previous


def pack_backup(directory: Path, destination: Path) -> None:
    manifest = {"version": 1, "sha256": {name: checksum(directory / name) for name in PAYLOADS}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
        pending = Path(file.name)
    try:
        with ZipFile(pending, "w") as archive:
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2) + "\n")
            for name in PAYLOADS:
                archive.write(directory / name, arcname=name)
        with destination.open("xb"):
            pass
        try:
            pending.replace(destination)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
    finally:
        pending.unlink(missing_ok=True)


def unpack_backup(source: Path, directory: Path) -> tuple[Release, Release | None, str]:
    with ZipFile(source) as archive:
        if sorted(archive.namelist()) != sorted((*PAYLOADS, MANIFEST)):
            raise ValueError("Unexpected or missing backup archive entries.")
        manifest = json.loads(archive.read(MANIFEST))
        if not isinstance(manifest, dict) or manifest.get("version") != 1:
            raise ValueError("Unsupported backup manifest.")
        hashes = manifest.get("sha256")
        if not isinstance(hashes, dict) or set(hashes) != set(PAYLOADS):
            raise ValueError("Invalid backup checksum manifest.")
        for name in PAYLOADS:
            target = directory / name
            with archive.open(name) as payload, target.open("wb") as file:
                shutil.copyfileobj(payload, file)
            if checksum(target) != hashes[name]:
                raise ValueError(f"Backup checksum mismatch for {name}.")
    current, previous = parse_history(json.loads((directory / "history.json").read_text(encoding="utf-8")))
    digest = hashlib.sha256("".join(hashes[name] for name in PAYLOADS).encode()).hexdigest()
    return current, previous, digest


def history_data(current: Release, previous: Release | None) -> dict:
    return {"last_healthy": release_record(current), "previous": release_record(previous) if previous else None}


def model_command(compose: tuple[str, ...], action: str, current: Release, previous: Release | None) -> tuple:
    helper = Path(__file__).resolve().with_name("model_state.py")
    mounts = ("--volume", f"{helper}:/app/docker/model_state.py:ro")
    if current.model_version or (previous and previous.model_version):
        source = helper.parent.parent / "src"
        mounts += (
            "--volume", f"{source / 'models/deployment.py'}:/app/src/models/deployment.py:ro",
            "--volume", f"{source / 'model_registry.py'}:/app/src/model_registry.py:ro",
        )
    return (
        *compose, "run", "--rm", "--no-deps", "-T",
        *mounts,
        "prepare-model", "python", "docker/model_state.py", action, json.dumps(history_data(current, previous)),
    )


def model_environment(release: Release) -> dict[str, str]:
    if image_revision(release.image) != release.revision:
        raise ValueError("The backup release and image disagree on the source revision.")
    return os.environ | {
        "MACHINEGUARD_IMAGE": release.image, "MACHINEGUARD_DEMO_RUN_ID": "",
        "MACHINEGUARD_DEMO_MODEL_VERSION": "", "MACHINEGUARD_DEMO_GATE_EVIDENCE": "",
    }


def backup(destination: Path) -> None:
    if destination.exists():
        raise ValueError("Choose a new backup file path.")
    compose, history, config = project_context()
    if not history.is_file():
        raise ValueError("Start a release successfully before creating a backup.")
    with closing(sqlite3.connect(history, timeout=300)) as connection, connection, TemporaryDirectory() as temporary:
        connection.execute("BEGIN IMMEDIATE")
        current, previous = read_history(connection)
        if current is None:
            raise ValueError("No healthy release has been recorded for this Compose project.")
        subprocess.run(("docker", "volume", "inspect", config["volumes"]["model-state"]["name"]),
                       stdout=subprocess.DEVNULL, check=True)
        env = model_environment(current)
        directory = Path(temporary)
        (directory / "history.json").write_text(json.dumps(history_data(current, previous), indent=2), encoding="utf-8")
        with (directory / PAYLOADS[1]).open("wb") as payload:
            subprocess.run(model_command(compose, "export", current, previous), stdout=payload, env=env, check=True)
        pack_backup(directory, destination)
    print(f"Backup created at {destination}")


def restore(source: Path) -> None:
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        current, previous, digest = unpack_backup(source, directory)
        compose, history, config = project_context()
        revision = output("git", "rev-parse", "--verify", "HEAD")
        if revision != current.revision:
            raise ValueError(f"Backup revision {current.revision} requires a matching Git checkout. Found {revision}.")
        env = model_environment(current)
        history.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(history, timeout=300)) as connection, connection:
            initialize_history(connection)
            connection.execute("BEGIN IMMEDIATE")
            if read_history(connection) != (None, None):
                raise ValueError("Choose a Compose project without recorded releases for recovery.")
            if output("docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={config['name']}"):
                raise ValueError("Choose a fresh Compose project or stop the failed recovery stack before retrying.")
            with (directory / PAYLOADS[1]).open("rb") as payload:
                command = model_command(compose, "restore", current, previous)
                subprocess.run((*command, "--digest", digest), stdin=payload, env=env, check=True)
            release, compose, env = launch(compose, current.image, current.monitoring, current)
            write_history(connection, release, None, previous)
    print(f"Restored backup {source}")
    show_release(release, compose, env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    if args.action == "backup":
        backup(archive)
    else:
        restore(archive)


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
