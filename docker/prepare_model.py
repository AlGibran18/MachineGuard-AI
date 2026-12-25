"""Create a verified MLflow run and select it for the Compose API."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.restore_ai4i import restore_ai4i
from src.models.artifacts import load_serving_artifact
from src.models.deployment import ModelSelection, resolve_champion, verify_registry_binding
from src.prepare_detector import (
    create_detector, drift_reference_recorded, existing_detector, prepare_drift_reference,
)
from src.source_revision import source_revision
from src.track_experiment import tracking_uri


WORKSPACE = Path(os.getenv("MACHINEGUARD_WORKSPACE", "/workspace"))
STATE = Path(os.getenv("MACHINEGUARD_STATE", "/state"))
STORE = STATE / "mlruns"
RUN_SELECTION = STATE / "run-id"


def verified_run(checkout_revision: str, run_id: str, store: Path, selection: ModelSelection | None = None) -> str | None:
    if not (store / "tracking.db").is_file():
        return None
    try:
        client = MlflowClient(tracking_uri=tracking_uri(store))
        run = client.get_run(run_id)
        if run.data.tags.get("mlflow.source.git.commit") != checkout_revision:
            return None
        if selection is not None:
            verify_registry_binding(client, selection, run)
        load_serving_artifact(client, run)
    except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
        print(f"Could not verify model run {run_id}. {error}", file=sys.stderr)
        return None
    return run_id


def reusable_run(checkout_revision: str, selection: Path, store: Path) -> str | None:
    if not selection.is_file():
        return None
    try:
        selected = ModelSelection.from_text(selection.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        print(f"Could not read the selected model run. {error}", file=sys.stderr)
        return None
    return verified_run(checkout_revision, selected.run_id, store, selected)


@contextmanager
def benchmark_dataset() -> Iterator[Path]:
    with TemporaryDirectory() as temporary:
        dataset = WORKSPACE / DEFAULT_DATA_PATH
        if not dataset.is_file():
            dataset = Path(temporary) / DEFAULT_DATA_PATH.name
            restore_ai4i(dataset)
        yield dataset


def ensure_detector() -> None:
    """Prepare the anomaly detector without letting a failure block the classifier deployment."""
    try:
        reference = existing_detector(STORE)
        if reference is None:
            with benchmark_dataset() as dataset:
                reference = create_detector(dataset, STORE, WORKSPACE)
        if not drift_reference_recorded(STORE, reference):
            with benchmark_dataset() as dataset:
                prepare_drift_reference(STORE, reference, dataset)
        print(f"Anomaly detector version {reference.version} is ready", file=sys.stderr)
    except (OSError, ValueError, BadZipFile, sqlite3.Error, subprocess.CalledProcessError, MlflowException) as error:
        print(f"Anomaly detection stays unavailable until a detector is prepared. {error}", file=sys.stderr)


def prepare_run() -> str:
    with benchmark_dataset() as dataset:
        result = subprocess.run(
            [sys.executable, "-m", "src.track_experiment", "--data", str(dataset),
             "--store", str(STORE), "--repository", str(WORKSPACE)],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )

    return json.loads(result.stdout)["run_id"]


def select_run(selection: ModelSelection) -> None:
    with NamedTemporaryFile(dir=STATE, mode="w", encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        file.write(selection.to_text() + "\n")
    try:
        pending.replace(RUN_SELECTION)
    finally:
        pending.unlink(missing_ok=True)


def main() -> None:
    from fcntl import LOCK_EX, flock

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true", help="Reuse a verified run for the current source revision")
    mode.add_argument("--stage", action="store_true", help="Prepare a run without updating the active selection")
    mode.add_argument("--stage-run", metavar="RUN_ID", help="Verify the exact run from a release record")
    mode.add_argument("--activate-run", metavar="RUN_ID", help="Set the selected run after the API is healthy")
    mode.add_argument("--stage-champion", action="store_true", help="Resolve and verify the registry champion")
    mode.add_argument("--stage-registered", metavar="SELECTION", help="Verify an exact recorded registry selection")
    mode.add_argument("--activate-registered", metavar="SELECTION", help="Persist the verified registry selection")
    args = parser.parse_args()

    image_revision = os.getenv("MACHINEGUARD_IMAGE_REVISION")
    checkout_revision = ""
    registered_mode = args.stage_champion or args.stage_registered or args.activate_registered
    if image_revision or args.reuse or args.stage or args.stage_run or args.activate_run or registered_mode:
        try:
            checkout_revision = source_revision(WORKSPACE)
        except (OSError, ValueError) as error:
            sys.exit(str(error))
        if image_revision and checkout_revision != image_revision:
            sys.exit(f"Image revision {image_revision} requires a matching Git checkout. Found {checkout_revision}.")

    with (STATE / "prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if registered_mode:
            try:
                if args.stage_champion:
                    if not (STORE / "tracking.db").is_file():
                        raise ValueError("Initialize the model registry in the Compose model volume first.")
                    selection = resolve_champion(MlflowClient(tracking_uri=tracking_uri(STORE)))
                else:
                    selection = ModelSelection.from_text(args.stage_registered or args.activate_registered)
                    if selection.model_version is None:
                        raise ValueError("A registered model selection is required.")
                if not verified_run(checkout_revision, selection.run_id, STORE, selection):
                    raise ValueError(f"Run {selection.run_id} could not be verified for revision {checkout_revision}.")
                if args.activate_registered:
                    select_run(selection)
                else:
                    ensure_detector()
                print(selection.to_text())
            except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
                sys.exit(str(error))
            return
        exact_run = args.stage_run or args.activate_run
        if exact_run:
            run_id = verified_run(checkout_revision, exact_run, STORE)
            if not run_id:
                sys.exit(f"Run {exact_run} could not be verified for revision {checkout_revision}.")
        else:
            run_id = reusable_run(checkout_revision, RUN_SELECTION, STORE) if args.reuse or args.stage else None
            if run_id:
                print(f"Reusing verified run {run_id}", file=sys.stderr)
            else:
                run_id = prepare_run()
                if args.reuse or args.stage:
                    print(f"Prepared verified run {run_id}", file=sys.stderr)

        if not args.activate_run:
            ensure_detector()
        if not (args.stage or args.stage_run):
            select_run(ModelSelection(run_id))

    launcher_mode = args.reuse or args.stage or args.stage_run or args.activate_run
    print(run_id if launcher_mode else f"Selected verified run {run_id}")


if __name__ == "__main__":
    main()
