"""Stream and recover the Compose model volume with its preparation lock held."""

import argparse
import json
import shutil
import sqlite3
import sys
import tarfile
from contextlib import closing, redirect_stdout
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from prepare_model import RUN_SELECTION, STATE, STORE, verified_run


PREDICTION_DB = STATE / "predictions.sqlite3"
FINAL_PROMOTION_DB = STORE / "final-promotions.db"


def verify_selection(history: dict) -> None:
    current = history["last_healthy"]
    marker = RUN_SELECTION.read_text(encoding="utf-8").strip()
    expected = current["run_id"]
    if current.get("model_version") is not None:
        expected = {key: current[key] for key in ("run_id", "model_version", "gate_evidence")}
    if (json.loads(marker) if marker.startswith("{") else marker) != expected:
        raise ValueError("The selected model differs from the recorded healthy release.")
    with redirect_stdout(sys.stderr):
        for release in (current, history["previous"]):
            if release and not verified_run(release["revision"], release["run_id"], STORE):
                raise ValueError(f"Unable to verify recorded run {release['run_id']}.")
            if release and release.get("model_version") is not None:
                from mlflow import MlflowClient
                from src.models.deployment import ModelSelection, verify_registry_binding
                from src.track_experiment import tracking_uri

                selection = ModelSelection(**{key: release[key] for key in ("run_id", "model_version", "gate_evidence")})
                client = MlflowClient(tracking_uri=tracking_uri(STORE))
                verify_registry_binding(client, selection, client.get_run(selection.run_id))


def permitted_member(member: tarfile.TarInfo) -> bool:
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or "\\" in member.name:
        return False
    if path.as_posix() in ("run-id", "mlruns/tracking.db", "predictions.sqlite3", "mlruns/final-promotions.db"):
        return member.isfile()
    if path.as_posix() == "mlruns/artifacts":
        return member.isdir()
    if path.parts[:2] == ("mlruns", "artifacts"):
        return member.isdir() or member.isfile()
    return False


def export_filter(member: tarfile.TarInfo) -> tarfile.TarInfo:
    if not permitted_member(member):
        raise ValueError(f"Unexpected model state entry {member.name}.")
    return member


def export_state(history: dict) -> None:
    with closing(sqlite3.connect(STORE / "registry-lock.db", timeout=30)) as lock, TemporaryDirectory() as directory:
        lock.execute("BEGIN IMMEDIATE")
        verify_selection(history)
        snapshot = Path(directory) / "tracking.db"
        with (
            closing(sqlite3.connect(f"file:{STORE / 'tracking.db'}?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(snapshot)) as target,
        ):
            source.backup(target)
        feedback_snapshot = Path(directory) / "predictions.sqlite3"
        if PREDICTION_DB.is_file():
            with (
                closing(sqlite3.connect(f"file:{PREDICTION_DB}?mode=ro", uri=True)) as source,
                closing(sqlite3.connect(feedback_snapshot)) as target,
            ):
                source.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
                if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise ValueError("Prediction history database failed its integrity check.")
        promotion_snapshot = Path(directory) / FINAL_PROMOTION_DB.name
        if FINAL_PROMOTION_DB.is_file():
            with (closing(sqlite3.connect(f"file:{FINAL_PROMOTION_DB}?mode=ro", uri=True)) as source,
                  closing(sqlite3.connect(promotion_snapshot)) as target):
                source.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
                if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise ValueError("Final promotion journal failed its integrity check.")
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
            archive.add(RUN_SELECTION, arcname="run-id", filter=export_filter)
            archive.add(snapshot, arcname="mlruns/tracking.db", filter=export_filter)
            archive.add(STORE / "artifacts", arcname="mlruns/artifacts", filter=export_filter)
            if feedback_snapshot.is_file():
                archive.add(feedback_snapshot, arcname="predictions.sqlite3", filter=export_filter)
            if promotion_snapshot.is_file():
                archive.add(promotion_snapshot, arcname="mlruns/final-promotions.db", filter=export_filter)


def extract_state(destination: Path) -> None:
    seen = set()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name).as_posix()
            if path in seen or not permitted_member(member):
                raise ValueError(f"Unexpected or duplicate model state entry {member.name}.")
            seen.add(path)
            archive.extract(member, destination, filter="data")
    if not {"run-id", "mlruns/tracking.db", "mlruns/artifacts"}.issubset(seen):
        raise ValueError("The model state archive is incomplete.")


def restore_state(history: dict, digest: str) -> None:
    receipt = STATE / "recovery-digest"
    if STORE.exists() or RUN_SELECTION.exists():
        if receipt.is_file() and receipt.read_text(encoding="utf-8").strip() == digest:
            verify_selection(history)
            return
        raise ValueError("Choose an empty model volume for recovery.")
    if receipt.exists() and receipt.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("Choose an empty model volume for recovery.")
    if {path.name for path in STATE.iterdir()} - {".machineguard-volume", "prepare.lock", receipt.name}:
        raise ValueError("Choose an empty model volume for recovery.")

    with TemporaryDirectory(dir=STATE, prefix="recovery-") as directory:
        staging = Path(directory)
        extract_state(staging)
        receipt.write_text(digest + "\n", encoding="utf-8")
        try:
            (staging / "mlruns").rename(STORE)
            (staging / "run-id").rename(RUN_SELECTION)
            if FINAL_PROMOTION_DB.is_file():
                with closing(sqlite3.connect(f"file:{FINAL_PROMOTION_DB}?mode=ro", uri=True)) as promotion_db:
                    if promotion_db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise ValueError("Recovered final promotion journal failed its integrity check.")
            if (staging / "predictions.sqlite3").is_file():
                (staging / "predictions.sqlite3").rename(PREDICTION_DB)
                with closing(sqlite3.connect(f"file:{PREDICTION_DB}?mode=ro", uri=True)) as prediction_db:
                    if prediction_db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise ValueError("Recovered prediction history database failed its integrity check.")
            verify_selection(history)
        except Exception:
            if STORE.exists():
                shutil.rmtree(STORE)
            RUN_SELECTION.unlink(missing_ok=True)
            PREDICTION_DB.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                PREDICTION_DB.with_name(PREDICTION_DB.name + suffix).unlink(missing_ok=True)
            receipt.unlink(missing_ok=True)
            raise


def main() -> None:
    from fcntl import LOCK_EX, flock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "restore"))
    parser.add_argument("history", type=json.loads)
    parser.add_argument("--digest", required=False)
    args = parser.parse_args()
    with (STATE / "prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if args.action == "export":
            export_state(args.history)
        else:
            if not args.digest:
                parser.error("Restore requires the verified archive digest.")
            restore_state(args.history, args.digest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sqlite3.Error, tarfile.TarError) as error:
        sys.exit(str(error))
