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


def reusable_run(checkout_revision: str, selection: Path, store: Path) -> str | None:
    if not selection.is_file() or not (store / "tracking.db").is_file():
        return None
    try:
        run_id = selection.read_text(encoding="utf-8").strip()
        client = MlflowClient(tracking_uri=tracking_uri(store))
        run = client.get_run(run_id)
        if run.data.tags.get("mlflow.source.git.commit") != checkout_revision:
            return None
        load_serving_artifact(client, run)
    except (OSError, ValueError, KeyError, MlflowException) as error:
        print(f"Preparing a replacement for the selected model. {error}", file=sys.stderr)
        return None
    return run_id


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

    run_id = json.loads(result.stdout)["run_id"]
    with NamedTemporaryFile(dir=STATE, mode="w", encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        file.write(run_id + "\n")
    try:
        pending.replace(RUN_SELECTION)
    finally:
        pending.unlink(missing_ok=True)
    return run_id


def main() -> None:
    from fcntl import LOCK_EX, flock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse a verified run for the current source revision")
    args = parser.parse_args()

    image_revision = os.getenv("MACHINEGUARD_IMAGE_REVISION")
    checkout_revision = ""
    if image_revision or args.reuse:
        checkout_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORKSPACE, text=True
        ).strip()
        if image_revision and checkout_revision != image_revision:
            sys.exit(f"Image revision {image_revision} requires a matching Git checkout. Found {checkout_revision}.")

    with (STATE / "prepare.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        run_id = reusable_run(checkout_revision, RUN_SELECTION, STORE) if args.reuse else None
        if run_id:
            print(f"Reusing verified run {run_id}", file=sys.stderr)
        else:
            run_id = prepare_run()
            if args.reuse:
                print(f"Selected verified run {run_id}", file=sys.stderr)

    print(run_id if args.reuse else f"Selected verified run {run_id}")


if __name__ == "__main__":
    main()
