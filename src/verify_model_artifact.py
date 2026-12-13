"""Verify a saved MLflow pipeline against the original AI4I validation predictions."""

import argparse
import json
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.models.artifacts import load_run_validation
from src.track_experiment import tracking_uri


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="MLflow run that contains the fitted pipeline")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    args = parser.parse_args()

    try:
        client = MlflowClient(tracking_uri=tracking_uri(args.store))
        run = client.get_run(args.run_id)
        model, _ = load_run_validation(client, run, args.data)
    except (OSError, KeyError, ValueError, MlflowException) as error:
        parser.error(str(error))

    print(json.dumps({"run_id": args.run_id, **model.verification}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
