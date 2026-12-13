"""Record the fixed AI4I XGBoost benchmark in a local MLflow SQLite store."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import time_ns

import yaml
from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException
from xgboost import __version__ as xgboost_version

from src.data.ai4i import BENCHMARK_DVC_MD5, BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.evaluate_final import FINAL_THRESHOLD
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.models.boosting import build_xgboost
from src.models.evaluation import evaluate_predictions


EXPERIMENT_NAME = "MachineGuard AI / AI4I benchmark"
DVC_POINTER = Path("data/raw/ai4i2020.csv.dvc")
MODEL_CARD = Path("reports/XGBOOST_MODEL_CARD.md")


def tracking_uri(store: Path) -> str:
    return f"sqlite:///{(store.resolve() / 'tracking.db').as_posix()}"


def record_run(
    store: Path,
    params: dict[str, object],
    metrics: dict[str, float | int],
    tags: dict[str, str],
    evidence: tuple[Path, ...],
) -> str:
    """Write a run and its evidence to the chosen local store."""
    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri(store))
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT_NAME, artifact_location=(store / "artifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    run = client.create_run(experiment_id, tags=tags, run_name="xgboost-fixed-threshold")
    run_id = run.info.run_id
    timestamp = time_ns() // 1_000_000
    try:
        client.log_batch(
            run_id,
            params=[Param(key, str(value)) for key, value in params.items()],
            metrics=[Metric(key, float(value), timestamp, 0) for key, value in metrics.items()],
        )
        for path in evidence:
            client.log_artifact(run_id, str(path), artifact_path="evidence")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def source_tags(repository: Path) -> dict[str, str]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).strip()
    return {"mlflow.source.git.commit": commit, "source.git_dirty": str(bool(changes)).lower()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Directory for local MLflow tracking")
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[1]
    pointer_path = repository / DVC_POINTER
    try:
        data, dataset_sha256 = load_dataset(args.data)
        if dataset_sha256 != BENCHMARK_SHA256:
            raise ValueError("The CSV SHA-256 differs from the original benchmark. Restore the UCI source file.")
        pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8"))
        outputs = pointer.get("outs", []) if isinstance(pointer, dict) else []
        if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict):
            raise ValueError("The AI4I DVC pointer must describe one dataset.")
        output = outputs[0]
        if (
            output.get("hash") != "md5"
            or output.get("md5") != BENCHMARK_DVC_MD5
            or output.get("path") != DEFAULT_DATA_PATH.name
        ):
            raise ValueError("The DVC pointer differs from the evaluated AI4I dataset.")
        tags = {
            **source_tags(repository),
            "dataset.dvc_pointer": DVC_POINTER.as_posix(),
            "dataset.dvc_md5": BENCHMARK_DVC_MD5,
            "threshold.source": "validation",
        }
        splits = split_dataset(data)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    model = build_xgboost().fit(splits.train.X, splits.train.y)
    params = {
        key: value for key, value in model.named_steps["xgbclassifier"].get_params().items()
        if value is not None
    }
    params.update({
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "decision_threshold": FINAL_THRESHOLD,
        "training_observations": len(splits.train.y),
        "training_failures": int(splits.train.y.sum()),
        "python_version": python_version(),
        "scikit_learn_version": version("scikit-learn"),
        "xgboost_version": xgboost_version,
    })
    metrics = {}
    for name, partition in (("validation", splits.validation), ("test", splits.test)):
        scores = model.predict_proba(partition.X)[:, 1]
        results = evaluate_predictions(partition.y, scores, threshold=FINAL_THRESHOLD)
        metrics.update({f"{name}_{key}": value for key, value in results.items()})
        metrics[f"{name}_observations"] = len(partition.y)
        metrics[f"{name}_failures"] = int(partition.y.sum())

    try:
        run_id = record_run(args.store, params, metrics, tags, (pointer_path, repository / MODEL_CARD))
    except (OSError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps({"run_id": run_id, "tracking_uri": tracking_uri(args.store)}, indent=2))


if __name__ == "__main__":
    main()
