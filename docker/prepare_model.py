"""Create a verified MLflow run and select it for the Compose API."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.restore_ai4i import restore_ai4i


WORKSPACE = Path("/workspace")
STATE = Path("/state")


def main() -> None:
    image_revision = os.getenv("MACHINEGUARD_IMAGE_REVISION")
    if image_revision:
        checkout_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORKSPACE, text=True
        ).strip()
        if checkout_revision != image_revision:
            sys.exit(f"Image revision {image_revision} requires a matching Git checkout. Found {checkout_revision}.")

    with TemporaryDirectory() as temporary:
        dataset = WORKSPACE / DEFAULT_DATA_PATH
        if not dataset.is_file():
            dataset = Path(temporary) / DEFAULT_DATA_PATH.name
            restore_ai4i(dataset)
        result = subprocess.run(
            [sys.executable, "-m", "src.track_experiment", "--data", str(dataset),
             "--store", str(STATE / "mlruns"), "--repository", str(WORKSPACE)],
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
        pending.replace(STATE / "run-id")
    finally:
        pending.unlink(missing_ok=True)
    print(f"Selected verified run {run_id}")


if __name__ == "__main__":
    main()
