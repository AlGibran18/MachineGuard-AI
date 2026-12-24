"""Build anomaly and explanation responses from the artifacts loaded by an API."""

import logging

from src.anomaly.artifacts import DETECTOR_MODEL, ReferenceDetector
from src.api.schemas import AnomalyResponse, Explanation, FeatureContribution, PredictionRequest
from src.data.ai4i import BENCHMARK_SHA256
from src.features.physics import PHYSICAL_FEATURES, add_physical_features
from src.features.schema import FEATURE_COLUMNS
from src.models.artifacts import ModelArtifact
from src.models.explainability import explain_observation


REQUEST_FIELDS = dict(zip(FEATURE_COLUMNS, PredictionRequest.model_fields, strict=True))
PHYSICAL_FIELDS = dict(zip(
    PHYSICAL_FEATURES, ("mechanical_power_w", "temperature_difference_k", "torque_wear_load_min_nm"), strict=True,
))
logger = logging.getLogger("uvicorn.error")


def detect(reference: ReferenceDetector, payload: PredictionRequest) -> AnomalyResponse:
    score = float(reference.detector.score(payload.to_model_input())[0])
    return AnomalyResponse(
        anomaly_score=score,
        is_anomaly=score >= reference.detector.threshold,
        anomaly_threshold=reference.detector.threshold,
        detector_model=DETECTOR_MODEL,
        detector_version=reference.version,
        detector_run_id=reference.run_id,
        reference_dataset_sha256=BENCHMARK_SHA256,
    )


def explain(artifact: ModelArtifact, payload: PredictionRequest, probability: float) -> Explanation | None:
    """Return a verified explanation, or None when it does not reproduce the served score."""
    try:
        result = explain_observation(artifact.pipeline, payload.to_model_input(), probability)
    except ValueError as error:
        logger.warning("Explanation rejected. %s", error)
        return None
    contributions = [
        FeatureContribution(feature=field, value=getattr(payload, field), contribution=result.contributions[column])
        for column, field in REQUEST_FIELDS.items()
    ]
    physical = add_physical_features(payload.to_model_input()).iloc[0]
    contributions += [
        FeatureContribution(feature=field, value=round(float(physical[column]), 4), contribution=result.contributions[column])
        for column, field in PHYSICAL_FIELDS.items() if column in result.contributions
    ]
    return Explanation(
        method=result.method,
        model_family=result.model_family,
        base_margin=result.base_margin,
        raw_margin=result.raw_margin,
        contributions=sorted(contributions, key=lambda item: abs(item.contribution), reverse=True),
        encoded_contributions=result.encoded_contributions,
    )
