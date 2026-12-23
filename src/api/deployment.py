"""Describe the served model, its registry state, and the running release."""

import json
import os
import re
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.exceptions import MlflowException

from src import __version__
from src.anomaly.artifacts import DETECTOR_MODEL, ReferenceDetector
from src.api.analysis import logger
from src.api.schemas import (
    REGISTRY_UNAVAILABLE, DeploymentResponse, DetectorDeployment, GateEvidence, PromotionDecision, RegisteredVersion,
    RegistryState, RolloutReview, ServedModel, SourcePromotion, VersionDetail,
)
from src.approve_feedback import alias_version as approved_alias
from src.final_promotion import FinalJournal, alias_version as production_alias, selection_state, selection_version
from src.model_registry import CHAMPION_ALIAS, EVIDENCE_TAG, MODEL_NAME, PREVIOUS_TAG
from src.models.artifacts import MANIFEST_TAG
from src.models.deployment import EVIDENCE_PATH, ModelSelection
from src.train_feedback import MODEL_NAMES


def benchmark_metrics(run: Run) -> dict[str, float]:
    return {name: float(value) for name, value in run.data.metrics.items() if name.startswith(("validation_", "test_"))}


def served_model(run: Run, selection: ModelSelection, threshold: float) -> ServedModel:
    tags, params = run.data.tags, run.data.params
    return ServedModel(
        run_id=selection.run_id, version=selection.model_version, model_family=tags.get("model.family"),
        decision_threshold=threshold, source_commit=tags.get("mlflow.source.git.commit"),
        dataset_sha256=params.get("dataset_sha256"),
        metrics=benchmark_metrics(run),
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


def version_detail(client: MlflowClient, version: str) -> VersionDetail | None:
    """Describe one registered version with its run and latest gate evidence."""
    try:
        registered = client.get_model_version(MODEL_NAME, version)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None
    run = client.get_run(registered.run_id)
    threshold = run.data.params.get("decision_threshold")
    evidence = evidence_error = None
    path = registered.tags.get(EVIDENCE_TAG)
    if path:
        try:
            evidence = gate_evidence(client, version, registered.run_id, path)
        except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
            logger.warning("Gate evidence for version %s could not be read. %s", version, error)
            evidence_error = "The recorded gate evidence could not be verified."
    return VersionDetail(
        version=version, run_id=registered.run_id, status=registered.status, model_family=run.data.tags.get("model.family"),
        previous_champion=registered.tags.get(PREVIOUS_TAG), decision_threshold=float(threshold) if threshold else None,
        source_commit=run.data.tags.get("mlflow.source.git.commit"), dataset_sha256=run.data.params.get("dataset_sha256"),
        manifest_sha256=registered.tags.get(MANIFEST_TAG), metrics=benchmark_metrics(run),
        evidence=evidence, evidence_error=evidence_error,
    )


def gate_evidence(client: MlflowClient, version: str, run_id: str, path: str) -> GateEvidence:
    if not re.fullmatch(EVIDENCE_PATH, path):
        raise ValueError("The gate evidence path is invalid.")
    report = json.loads(Path(client.download_artifacts(run_id, path)).read_text(encoding="utf-8"))
    if (
        report["model"] != MODEL_NAME or str(report["version"]) != version or report["evidence"] != path
        or report["candidate"]["run_id"] != run_id
    ):
        raise ValueError("The gate evidence belongs to a different model version.")
    champion = report.get("champion_assessment")
    return GateEvidence(
        path=path, operation=report["operation"], decision=report["decision"], evaluated_at=report["evaluated_at"],
        compared_with=report.get("compared_with"), replaced_version=report.get("replaced_version"),
        false_positive_budget=report["false_positive_budget"], reasons=report.get("reasons", []),
        metrics=report["candidate"]["metrics"], champion_metrics=champion["metrics"] if champion else None,
    )


def source_promotions(client: MlflowClient, store: Path) -> list[SourcePromotion]:
    """Read the approved and production aliases with the final promotion journal of each feedback source."""
    promotions = []
    for source, registry_model in MODEL_NAMES.items():
        approved, production = approved_alias(client, source), production_alias(client, source)
        state = SourcePromotion(
            source=source, registry_model=registry_model, approved_version=approved, production_version=production,
            status="production" if production else "approved" if approved else "none",
        )
        promotions.append(state)
        try:
            records = FinalJournal(store).records(source)
            active, _, pending = selection_state(records)
            state.decisions = [PromotionDecision(
                action=event["action"], state=event["state"], recorded_at=event["recorded_at"],
                promotion_id=event["after"]["promotion_id"] if event["after"] else None,
                model_version=selection_version(event["after"]),
            ) for event in reversed(records)]
            if active:
                state.promotion_id, state.approval_run_id = active["promotion_id"], active["approval"]["approval_run_id"]
                state.reviews = [RolloutReview(
                    percentage=item["reviewed_percentage"], run_id=item["run_id"], rollout_id=item["rollout_id"],
                ) for item in active["evidence"]]
            if pending:
                state.status = "pending"
            elif selection_version(active) != production:
                state.status = "inconsistent"
        except (ValueError, KeyError, TypeError) as error:
            logger.warning("The %s promotion journal could not be verified. %s", source, error)
            state.status = "inconsistent"
    return promotions
