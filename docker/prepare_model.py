"""Create a verified MLflow run and select it for the Compose API."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.restore_ai4i import restore_ai4i
from src.models.artifacts import load_serving_artifact
from src.track_experiment import tracking_uri


WORKSPACE = Path("/workspace")
STATE = Path("/state")
STORE = STATE / "mlruns"
RUN_SELECTION = STATE / "run-id"


def verified_run(checkout_revision: str, run_id: str, store: Path) -> str | None:
    if not (store / "tracking.db").is_file():
        return None
    try:
        client = MlflowClient(tracking_uri=tracking_uri(store))
        run = client.get_run(run_id)
        if run.data.tags.get("mlflow.source.git.commit") != checkout_revision:
            return None
        load_serving_artifact(client, run)
    except (OSError, ValueError, KeyError, MlflowException) as error:
        print(f"Could not verify model run {run_id}. {error}", file=sys.stderr)
        return None
    return run_id


def reusable_run(checkout_revision: str, selection: Path, store: Path) -> str | None:
    if not selection.is_file():
        return None
    try:
        run_id = selection.read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as error:
        print(f"Could not read the selected model run. {error}", file=sys.stderr)
        return None
    return verified_run(checkout_revision, run_id, store)


def prepare_run() -> str:
    with TemporaryDirectory() as temporary:
        dataset = WORKSPACE / DEFAULT_DATA_PATH
        if not dataset.is_file():
            dataset = Path(temporary) / DEFAULT_DATA_PATH.name
            restore_ai4i(dataset)
        result = subprocess.run(
            [sys.executable, "-m", "src.track_experiment", "--data", str(dataset),
             "--store", str(STORE), "--repository", str(WORKSPACE)],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )

    return json.loads(result.stdout)["run_id"]


def select_run(run_id: str) -> None:
    with NamedTemporaryFile(dir=STATE, mode="w", encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        file.write(run_id + "\n")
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
    args = parser.parse_args()

    image_revision = os.getenv("MACHINEGUARD_IMAGE_REVISION")
    checkout_revision = ""
    if image_revision or args.reuse or args.stage or args.stage_run or args.activate_run:
        checkout_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORKSPACE, text=True
        ).strip()
        if image_revision and checkout_revision != image_revision:
            sys.exit(f"Image revision {image_revision} requires a matching Git checkout. Found {checkout_revision}.")

    with (STATE / "prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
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

        if not (args.stage or args.stage_run):
            select_run(run_id)

    launcher_mode = args.reuse or args.stage or args.stage_run or args.activate_run
    print(run_id if launcher_mode else f"Selected verified run {run_id}")


if __name__ == "__main__":
    main()
