"""Verify a saved MLflow pipeline against the original AI4I validation predictions."""

import argparse
import json
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.features.preprocessing import split_dataset
from src.models.artifacts import ARTIFACT_PATH, MANIFEST_TAG, verify_model_bundle
from src.track_experiment import tracking_uri


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="MLflow run that contains the fitted pipeline")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        if dataset_sha256 != BENCHMARK_SHA256:
            raise ValueError("The CSV SHA-256 differs from the original benchmark.")
        client = MlflowClient(tracking_uri=tracking_uri(args.store))
        run = client.get_run(args.run_id)
        manifest_sha256 = run.data.tags.get(MANIFEST_TAG)
        if not manifest_sha256 or run.data.params.get("dataset_sha256") != dataset_sha256:
            raise ValueError("The run must reference a model manifest for this dataset version.")
        bundle = Path(client.download_artifacts(args.run_id, ARTIFACT_PATH))
        validation = split_dataset(data, random_state=int(run.data.params["split_seed"])).validation.X
        result = verify_model_bundle(bundle, manifest_sha256, args.run_id, dataset_sha256, validation)
    except (OSError, KeyError, ValueError, MlflowException) as error:
        parser.error(str(error))

    print(json.dumps({"run_id": args.run_id, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
