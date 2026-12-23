"""Persist, register, and verify the AI4I reference anomaly detector."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import skops.io
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.anomaly.isolation_forest import N_ESTIMATORS, QUANTILE_METHOD, REFERENCE_QUANTILE, AnomalyDetector
from src.data.ai4i import BENCHMARK_SHA256
from src.features.preprocessing import DEFAULT_RANDOM_STATE, DataSplits
from src.features.schema import FEATURE_COLUMNS
from src.model_registry import registry_lock
from src.models.artifacts import (
    MANIFEST_NAME, MANIFEST_TAG, REFERENCE_FILE, SCORE_ATOL, SCORE_RTOL, checked_manifest, package_hashes,
)
from src.track_experiment import tracking_uri


DETECTOR_MODEL = "machineguard-ai4i-anomaly"
REFERENCE_ALIAS = "reference"
EXPERIMENT_NAME = "MachineGuard AI / AI4I anomaly reference"
ARTIFACT_PATH = "detector"
DETECTOR_FILE = "detector.skops"
VERIFICATION_TAG = "anomaly.verification"
# Skops does not bounds-check tree node indices, so this type is loaded only from a checksummed bundle.
TRUSTED_DETECTOR_TYPES = ["sklearn.tree._tree.Tree"]
PROTOCOL = {
    "n_estimators": N_ESTIMATORS,
    "reference_quantile": REFERENCE_QUANTILE,
    "quantile_method": QUANTILE_METHOD,
    "split_seed": DEFAULT_RANDOM_STATE,
}


@dataclass(frozen=True)
class ReferenceDetector:
    detector: AnomalyDetector
    run_id: str
    version: str


def detector_dependencies() -> dict[str, str]:
    return {name: version(name) for name in ("numpy", "scikit-learn", "scipy", "skops")}


def save_detector_bundle(
    directory: Path, detector: AnomalyDetector, validation: pd.DataFrame, run_id: str,
    dataset_sha256: str, tags: dict[str, str],
) -> str:
    """Save the fitted detector, its validation scores, and a checksummed manifest."""
    directory.mkdir(parents=True)
    skops.io.dump(detector.pipeline, directory / DETECTOR_FILE)
    scores = detector.score(validation)
    reference = {
        "row_indices": validation.index.tolist(),
        "scores": scores.tolist(),
        "flags": (scores >= detector.threshold).tolist(),
    }
    (directory / REFERENCE_FILE).write_text(json.dumps(reference, allow_nan=False), encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "git_commit": tags["mlflow.source.git.commit"],
        "git_dirty": tags["source.git_dirty"] == "true",
        "dataset_sha256": dataset_sha256,
        "protocol": PROTOCOL,
        "anomaly_threshold": detector.threshold,
        "feature_names": list(FEATURE_COLUMNS),
        "dependencies": detector_dependencies(),
        "files_sha256": package_hashes(directory),
    }
    content = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
    (directory / MANIFEST_NAME).write_bytes(content)
    return sha256(content).hexdigest()


def load_detector_bundle(
    directory: Path, manifest_sha256: str, run_id: str, dataset_sha256: str
) -> AnomalyDetector:
    """Load a detector only after its manifest, files, protocol, and library versions match."""
    manifest = checked_manifest(directory, manifest_sha256, run_id, dataset_sha256)
    if manifest["protocol"] != PROTOCOL or tuple(manifest["feature_names"]) != FEATURE_COLUMNS:
        raise ValueError("The detector uses a different anomaly protocol or input schema.")
    if manifest["dependencies"] != detector_dependencies():
        raise ValueError("The detector was saved with different library versions. Prepare it again.")
    threshold = float(manifest["anomaly_threshold"])
    if not np.isfinite(threshold):
        raise ValueError("The anomaly threshold must be finite.")
    pipeline = skops.io.load(directory / DETECTOR_FILE, trusted=TRUSTED_DETECTOR_TYPES)
    if tuple(pipeline.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("The fitted detector uses a different input schema.")
    return AnomalyDetector(pipeline, threshold)


def verify_detector_scores(detector: AnomalyDetector, directory: Path, validation: pd.DataFrame) -> dict:
    """Compare a reloaded detector with the validation scores recorded when it was saved."""
    reference = json.loads((directory / REFERENCE_FILE).read_text(encoding="utf-8"))
    if reference["row_indices"] != validation.index.tolist():
        raise ValueError("The validation rows differ from those used when the detector was saved.")
    scores, expected = detector.score(validation), np.asarray(reference["scores"])
    if not np.allclose(scores, expected, rtol=SCORE_RTOL, atol=SCORE_ATOL):
        raise ValueError("The reloaded detector scores differ beyond the required tolerance.")
    flags = scores >= detector.threshold
    if flags.tolist() != reference["flags"]:
        raise ValueError("The reloaded detector changes one or more anomaly flags.")
    return {
        "validation_rows": len(scores),
        "validation_flags": int(flags.sum()),
        "max_absolute_score_difference": float(np.max(np.abs(scores - expected), initial=0.0)),
    }


def load_reference_detector(client: MlflowClient) -> ReferenceDetector:
    """Resolve the reference alias and verify its run, registry binding, and artifact."""
    registered = client.get_model_version_by_alias(DETECTOR_MODEL, REFERENCE_ALIAS)
    run = client.get_run(registered.run_id)
    manifest_sha256 = run.data.tags.get(MANIFEST_TAG)
    if run.info.status != "FINISHED" or run.data.tags.get(VERIFICATION_TAG) != "passed":
        raise ValueError("The reference detector run did not pass verification.")
    if (
        registered.status != "READY"
        or registered.source != f"{run.info.artifact_uri.rstrip('/')}/{ARTIFACT_PATH}"
        or not manifest_sha256
        or registered.tags.get(MANIFEST_TAG) != manifest_sha256
    ):
        raise ValueError("The detector registry version does not match its verified run.")
    with TemporaryDirectory(prefix="machineguard-detector-") as staging:
        directory = Path(client.download_artifacts(run.info.run_id, ARTIFACT_PATH, dst_path=staging))
        detector = load_detector_bundle(directory, manifest_sha256, run.info.run_id, BENCHMARK_SHA256)
    if detector.threshold != float(run.data.params["anomaly_threshold"]):
        raise ValueError("The manifest and MLflow run disagree on the anomaly threshold.")
    return ReferenceDetector(detector, run.info.run_id, str(registered.version))


def record_detector(
    store: Path, detector: AnomalyDetector, splits: DataSplits, tags: dict[str, str]
) -> ReferenceDetector:
    """Save, verify, and register a fitted detector, then move the reference alias to it."""
    store = store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri(store))
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        EXPERIMENT_NAME, artifact_location=(store / "artifacts").as_uri()
    )
    run_id = client.create_run(experiment_id, tags=tags, run_name="isolation-forest-reference").info.run_id
    try:
        params = {
            **PROTOCOL, "dataset_sha256": BENCHMARK_SHA256, "anomaly_threshold": detector.threshold,
            "reference_observations": int(splits.train.y.eq(0).sum()),
        }
        for name, value in params.items():
            client.log_param(run_id, name, value)
        with TemporaryDirectory(dir=store, prefix="detector-") as temporary:
            bundle = Path(temporary) / "bundle"
            digest = save_detector_bundle(bundle, detector, splits.validation.X, run_id, BENCHMARK_SHA256, tags)
            client.log_artifacts(run_id, str(bundle), artifact_path=ARTIFACT_PATH)
            # Verify the stored copy, because that is the copy served later.
            stored = Path(client.download_artifacts(run_id, ARTIFACT_PATH, dst_path=temporary))
            reloaded = load_detector_bundle(stored, digest, run_id, BENCHMARK_SHA256)
            verification = verify_detector_scores(reloaded, stored, splits.validation.X)
        client.log_dict(run_id, verification, "evidence/detector_verification.json")
        client.set_tag(run_id, MANIFEST_TAG, digest)
        client.set_tag(run_id, VERIFICATION_TAG, "passed")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")

    source = f"{client.get_run(run_id).info.artifact_uri.rstrip('/')}/{ARTIFACT_PATH}"
    with registry_lock(store):
        try:
            client.get_registered_model(DETECTOR_MODEL)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            client.create_registered_model(DETECTOR_MODEL)
        registered = client.create_model_version(DETECTOR_MODEL, source, run_id=run_id, tags={MANIFEST_TAG: digest})
        client.set_registered_model_alias(DETECTOR_MODEL, REFERENCE_ALIAS, str(registered.version))
    return load_reference_detector(client)
