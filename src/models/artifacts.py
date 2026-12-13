"""Package the fitted XGBoost pipeline and verify its validation predictions."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version

import mlflow.sklearn
import numpy as np
import pandas as pd
import skops.io
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from src.data.ai4i import BENCHMARK_SHA256
from src.data.validation import load_dataset
from src.features.preprocessing import DataPartition, split_dataset


ARTIFACT_PATH = "model"
MANIFEST_NAME = "manifest.json"
MANIFEST_TAG = "model.manifest_sha256"
MODEL_FILE = "model.skops"
REFERENCE_FILE = "validation_reference.json"
SCORE_RTOL = 1e-6
SCORE_ATOL = 1e-8
TRUSTED_MODEL_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


@dataclass(frozen=True)
class ModelSnapshot:
    model: Pipeline
    validation_inputs: pd.DataFrame
    validation_probabilities: np.ndarray
    dataset_path: Path


@dataclass(frozen=True)
class VerifiedModel:
    pipeline: Pipeline
    threshold: float
    failure_probabilities: np.ndarray
    verification: dict[str, float | int]


def package_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Model bundles cannot contain symbolic links.")
        if path.is_file() and path != directory / MANIFEST_NAME:
            hashes[path.relative_to(directory).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return hashes


def save_model_bundle(
    directory: Path,
    snapshot: ModelSnapshot,
    run_id: str,
    params: dict[str, object],
    tags: dict[str, str],
) -> str:
    """Save the fitted pipeline, score references, and a checksummed manifest."""
    dependencies = {name: version(name) for name in ("mlflow", "numpy", "pandas", "scikit-learn", "scipy", "skops")}
    try:
        dependencies["xgboost-cpu"] = version("xgboost-cpu")
    except PackageNotFoundError:
        dependencies["xgboost"] = version("xgboost")
    mlflow.sklearn.save_model(
        snapshot.model,
        str(directory),
        serialization_format="skops",
        skops_trusted_types=TRUSTED_MODEL_TYPES,
        signature=infer_signature(snapshot.validation_inputs, snapshot.validation_probabilities),
        pyfunc_predict_fn="predict_proba",
        pip_requirements=[f"{name}=={release}" for name, release in dependencies.items()],
    )

    threshold = float(params["decision_threshold"])
    scores = snapshot.validation_probabilities[:, 1]
    reference = {
        "row_indices": snapshot.validation_inputs.index.tolist(),
        "scores": scores.tolist(),
        "decisions": (scores >= threshold).astype(int).tolist(),
    }
    (directory / REFERENCE_FILE).write_text(json.dumps(reference, allow_nan=False), encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "git_commit": tags["mlflow.source.git.commit"],
        "git_dirty": tags["source.git_dirty"] == "true",
        "dataset_sha256": params["dataset_sha256"],
        "dvc_pointer": tags["dataset.dvc_pointer"],
        "dvc_md5": tags["dataset.dvc_md5"],
        "split_seed": params["split_seed"],
        "decision_threshold": threshold,
        "feature_schema": [
            {"name": name, "dtype": str(dtype)} for name, dtype in snapshot.validation_inputs.dtypes.items()
        ],
        "python_version": python_version(),
        "dependencies": dependencies,
        "files_sha256": package_hashes(directory),
    }
    content = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
    (directory / MANIFEST_NAME).write_bytes(content)
    return sha256(content).hexdigest()


def load_verified_model_bundle(
    directory: Path,
    manifest_sha256: str,
    run_id: str,
    dataset_sha256: str,
    validation_inputs: pd.DataFrame,
) -> VerifiedModel:
    """Read the persisted pipeline after checking its hashes, scores, and decisions."""
    manifest_path = directory / MANIFEST_NAME
    if manifest_path.is_symlink():
        raise ValueError("The model manifest cannot be a symbolic link.")
    content = manifest_path.read_bytes()
    if sha256(content).hexdigest() != manifest_sha256:
        raise ValueError("The model manifest checksum differs from the MLflow run.")
    manifest = json.loads(content)
    if manifest["run_id"] != run_id or manifest["dataset_sha256"] != dataset_sha256:
        raise ValueError("The model manifest refers to a different run or dataset.")
    if package_hashes(directory) != manifest["files_sha256"]:
        raise ValueError("A model bundle file differs from the checksummed manifest.")

    feature_schema = [{"name": name, "dtype": str(dtype)} for name, dtype in validation_inputs.dtypes.items()]
    if feature_schema != manifest["feature_schema"]:
        raise ValueError("The validation feature schema differs from the model manifest.")
    reference = json.loads((directory / REFERENCE_FILE).read_text(encoding="utf-8"))
    if reference["row_indices"] != validation_inputs.index.tolist():
        raise ValueError("The validation rows differ from those used when the model was saved.")

    model = skops.io.load(directory / MODEL_FILE, trusted=TRUSTED_MODEL_TYPES)
    scores = model.predict_proba(validation_inputs)[:, 1]
    expected_scores = np.asarray(reference["scores"])
    if scores.shape != expected_scores.shape or not np.allclose(
        scores, expected_scores, rtol=SCORE_RTOL, atol=SCORE_ATOL
    ):
        raise ValueError("The reloaded model scores differ beyond the required tolerance.")
    threshold = float(manifest["decision_threshold"])
    decisions = (scores >= threshold).astype(int)
    if not np.array_equal(decisions, reference["decisions"]):
        raise ValueError("The reloaded model changes one or more threshold decisions.")

    verification = {
        "validation_rows": len(scores),
        "matching_decisions": len(decisions),
        "max_absolute_score_difference": float(np.max(np.abs(scores - expected_scores), initial=0.0)),
        "rtol": SCORE_RTOL,
        "atol": SCORE_ATOL,
    }
    return VerifiedModel(model, threshold, scores, verification)


def verify_model_bundle(
    directory: Path,
    manifest_sha256: str,
    run_id: str,
    dataset_sha256: str,
    validation_inputs: pd.DataFrame,
) -> dict[str, float | int]:
    """Return the validation parity results for a saved pipeline."""
    return load_verified_model_bundle(
        directory, manifest_sha256, run_id, dataset_sha256, validation_inputs
    ).verification


def load_run_validation(
    client: MlflowClient, run: Run, dataset_path: Path
) -> tuple[VerifiedModel, DataPartition]:
    """Reconstruct the validation partition and verify the run's saved pipeline."""
    data, dataset_sha256 = load_dataset(dataset_path)
    if dataset_sha256 != BENCHMARK_SHA256:
        raise ValueError("The CSV SHA-256 differs from the original benchmark.")
    manifest_sha256 = run.data.tags.get(MANIFEST_TAG)
    if not manifest_sha256 or run.data.params.get("dataset_sha256") != dataset_sha256:
        raise ValueError("The run must reference a model manifest for this dataset version.")

    validation = split_dataset(data, random_state=int(run.data.params["split_seed"])).validation
    bundle = Path(client.download_artifacts(run.info.run_id, ARTIFACT_PATH))
    model = load_verified_model_bundle(
        bundle, manifest_sha256, run.info.run_id, dataset_sha256, validation.X
    )
    return model, validation
