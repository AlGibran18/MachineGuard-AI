"""Describe the served model, its registry state, and the running release."""

import os

from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.exceptions import MlflowException

from src import __version__
from src.anomaly.artifacts import DETECTOR_MODEL, ReferenceDetector
from src.api.analysis import logger
from src.api.schemas import (
    REGISTRY_UNAVAILABLE, DeploymentResponse, DetectorDeployment, RegisteredVersion, RegistryState, ServedModel,
)
from src.model_registry import CHAMPION_ALIAS, MODEL_NAME
from src.models.deployment import ModelSelection


def served_model(run: Run, selection: ModelSelection, threshold: float) -> ServedModel:
    tags, params = run.data.tags, run.data.params
    return ServedModel(
        run_id=selection.run_id, version=selection.model_version, model_family=tags.get("model.family"),
        decision_threshold=threshold, source_commit=tags.get("mlflow.source.git.commit"),
        dataset_sha256=params.get("dataset_sha256"),
        metrics={name: float(value) for name, value in run.data.metrics.items() if name.startswith(("validation_", "test_"))},
    )


def registry_state(client: MlflowClient) -> RegistryState:
    """Read the current versions and champion alias, which can change while the API is running."""
    try:
        aliases = client.get_registered_model(MODEL_NAME).aliases
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return RegistryState(model=MODEL_NAME, champion=None, versions=[])
    champion = aliases.get(CHAMPION_ALIAS)
    versions = sorted(client.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda item: -int(item.version))
    return RegistryState(
        model=MODEL_NAME, champion=str(champion) if champion is not None else None,
        versions=[
            RegisteredVersion(version=str(item.version), run_id=item.run_id, status=item.status) for item in versions
        ],
    )


def describe_deployment(client: MlflowClient, model: ServedModel, detector: ReferenceDetector | None) -> DeploymentResponse:
    registry = None
    try:
        registry = registry_state(client)
    except (OSError, ValueError, MlflowException) as error:
        logger.warning("The model registry could not be read. %s", error)
    return DeploymentResponse(
        api_version=__version__, image_revision=os.getenv("MACHINEGUARD_IMAGE_REVISION") or None, model=model,
        detector=None if detector is None else DetectorDeployment(
            model=DETECTOR_MODEL, version=detector.version, run_id=detector.run_id,
            anomaly_threshold=detector.detector.threshold,
        ),
        registry=registry, registry_error=None if registry else REGISTRY_UNAVAILABLE,
    )
