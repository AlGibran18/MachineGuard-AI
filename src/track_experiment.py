"""Record the fixed AI4I benchmark or a validation-only candidate in MLflow."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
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
from src.models.artifacts import ARTIFACT_PATH, MANIFEST_TAG, ModelSnapshot, save_model_bundle
from src.models.boosting import build_xgboost
from src.models.evaluation import FALSE_POSITIVE_BUDGET, evaluate_predictions, threshold_within_false_positive_budget
from src.models.logistic import build_logistic_baseline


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
    *,
    snapshot: ModelSnapshot | None = None,
    run_name: str = "xgboost-fixed-threshold",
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

    run = client.create_run(experiment_id, tags=tags, run_name=run_name)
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
        if snapshot is not None:
            with TemporaryDirectory(dir=store, prefix="model-") as tmp:
                bundle = Path(tmp) / "pipeline"
                digest = save_model_bundle(bundle, snapshot, run_id, params, tags)
                client.log_artifacts(run_id, str(bundle), artifact_path=ARTIFACT_PATH)
                client.set_tag(run_id, MANIFEST_TAG, digest)

            verification = subprocess.run(
                [sys.executable, "-m", "src.verify_model_artifact", "--run-id", run_id,
                 "--store", str(store), "--data", str(snapshot.dataset_path.resolve())],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
            )
            if verification.returncode:
                raise ValueError(f"Model verification failed. {verification.stderr.strip()}")
            client.log_dict(run_id, json.loads(verification.stdout), "evidence/model_verification.json")
            client.set_tag(run_id, "model.verification", "passed")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def source_tags(repository: Path) -> dict[str, str]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).strip()
    return {"mlflow.source.git.commit": commit, "source.git_dirty": str(bool(changes)).lower()}


def train_benchmark(
    data_path: Path, store: Path, repository: Path, candidate: str | None = None,
    *, extra_tags: dict[str, str] | None = None,
) -> str:
    """Train and verify the fixed benchmark or a validation-only model candidate."""
    if candidate not in (None, "xgboost", "logistic-regression"):
        raise ValueError("Unsupported candidate model family.")
    repository = repository.resolve()
    pointer_path = repository / DVC_POINTER
    data, dataset_sha256 = load_dataset(data_path)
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
        **(extra_tags or {}),
        **source_tags(repository),
        "dataset.dvc_pointer": DVC_POINTER.as_posix(),
        "dataset.dvc_md5": BENCHMARK_DVC_MD5,
        "threshold.source": "validation",
    }
    splits = split_dataset(data)

    family = candidate or "xgboost"
    model = (build_xgboost() if family == "xgboost" else build_logistic_baseline()).fit(splits.train.X, splits.train.y)
    validation_probabilities = model.predict_proba(splits.validation.X)
    threshold = FINAL_THRESHOLD
    if candidate:
        threshold = threshold_within_false_positive_budget(
            splits.validation.y, validation_probabilities[:, 1], budget=FALSE_POSITIVE_BUDGET
        )
    tags.update({"model.family": family, "evaluation.scope": "validation" if candidate else "fixed-benchmark"})
    params = {
        key: value for key, value in model.steps[-1][1].get_params().items()
        if value is not None
    }
    params.update({
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "decision_threshold": threshold,
        "training_observations": len(splits.train.y),
        "training_failures": int(splits.train.y.sum()),
        "python_version": python_version(),
        "scikit_learn_version": version("scikit-learn"),
        "xgboost_version": xgboost_version,
    })
    metrics = {}
    evaluations = [("validation", splits.validation, validation_probabilities)]
    if not candidate:
        evaluations.append(("test", splits.test, model.predict_proba(splits.test.X)))
    for name, partition, probabilities in evaluations:
        scores = probabilities[:, 1]
        results = evaluate_predictions(partition.y, scores, threshold=threshold)
        metrics.update({f"{name}_{key}": value for key, value in results.items()})
        metrics[f"{name}_observations"] = len(partition.y)
        metrics[f"{name}_failures"] = int(partition.y.sum())

    return record_run(
        store, params, metrics, tags,
        (pointer_path,) if candidate else (pointer_path, repository / MODEL_CARD),
        snapshot=ModelSnapshot(model, splits.validation.X, validation_probabilities, data_path),
        run_name=f"{family}-candidate" if candidate else "xgboost-fixed-threshold",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Directory for local MLflow tracking")
    parser.add_argument("--candidate", choices=("xgboost", "logistic-regression"), help="Record a validation-only candidate")
    parser.add_argument(
        "--repository", type=Path, default=Path(__file__).resolve().parents[1],
        help="Git checkout used for lineage and benchmark evidence",
    )
    args = parser.parse_args()
    try:
        run_id = train_benchmark(args.data, args.store, args.repository, args.candidate)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps({"run_id": run_id, "tracking_uri": tracking_uri(args.store)}, indent=2))


if __name__ == "__main__":
    main()
