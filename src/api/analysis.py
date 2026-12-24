"""Build anomaly and explanation responses from the artifacts loaded by an API."""

import logging

import numpy as np
import pandas as pd

from src.anomaly.artifacts import DETECTOR_MODEL, ReferenceDetector
from src.api.schemas import AnomalyResponse, Explanation, FeatureContribution, PredictionRequest, model_inputs
from src.data.ai4i import BENCHMARK_SHA256
from src.features.physics import PHYSICAL_FEATURES, add_physical_features
from src.features.schema import FEATURE_COLUMNS
from src.models.artifacts import ModelArtifact
from src.models.explainability import explain_observation, explain_observations


REQUEST_FIELDS = dict(zip(FEATURE_COLUMNS, PredictionRequest.model_fields, strict=True))
PHYSICAL_FIELDS = dict(zip(
    PHYSICAL_FEATURES, ("mechanical_power_w", "temperature_difference_k", "torque_wear_load_min_nm"), strict=True,
))
logger = logging.getLogger("uvicorn.error")


def detect(reference: ReferenceDetector, payload: PredictionRequest) -> AnomalyResponse:
    return anomaly_response(reference, float(reference.detector.score(payload.to_model_input())[0]))


def anomaly_response(reference: ReferenceDetector, score: float) -> AnomalyResponse:
    return AnomalyResponse(
        anomaly_score=score,
        is_anomaly=score >= reference.detector.threshold,
        anomaly_threshold=reference.detector.threshold,
        detector_model=DETECTOR_MODEL,
        detector_version=reference.version,
        detector_run_id=reference.run_id,
        reference_dataset_sha256=BENCHMARK_SHA256,
    )


def feature_contributions(
    payload: PredictionRequest, physical: dict[str, float], contributions: dict[str, float],
) -> list[FeatureContribution]:
    """Name the readings and calculated values, from the largest to the smallest absolute effect."""
    items = [
        FeatureContribution(feature=field, value=getattr(payload, field), contribution=contributions[column])
        for column, field in REQUEST_FIELDS.items()
    ]
    items += [
        FeatureContribution(feature=field, value=round(float(physical[column]), 4), contribution=contributions[column])
        for column, field in PHYSICAL_FIELDS.items() if column in contributions
    ]
    return sorted(items, key=lambda item: abs(item.contribution), reverse=True)


def explain(artifact: ModelArtifact, payload: PredictionRequest, probability: float) -> Explanation | None:
    """Return a verified explanation, or None when it does not reproduce the served score."""
    inputs = payload.to_model_input()
    try:
        result = explain_observation(artifact.pipeline, inputs, probability)
    except ValueError as error:
        logger.warning("Explanation rejected. %s", error)
        return None
    return Explanation(
        method=result.method,
        model_family=result.model_family,
        base_margin=result.base_margin,
        raw_margin=result.raw_margin,
        contributions=feature_contributions(payload, add_physical_features(inputs).iloc[0].to_dict(), result.contributions),
        encoded_contributions=result.encoded_contributions,
    )


def leading_contributions(
    artifact: ModelArtifact, payloads: list[PredictionRequest], inputs: pd.DataFrame, probabilities: np.ndarray,
) -> list[FeatureContribution | None]:
    """Return the largest effect of each row. One unverified explanation does not withhold the others."""
    try:
        results = [item.contributions for item in explain_observations(artifact.pipeline, inputs, probabilities)]
    except ValueError:
        single = [explain(artifact, payload, float(value)) for payload, value in zip(payloads, probabilities, strict=True)]
        return [item.contributions[0] if item else None for item in single]
    physical = add_physical_features(inputs).to_dict("records")
    return [feature_contributions(*row)[0] for row in zip(payloads, physical, results, strict=True)]


def analyze_batch(
    artifact: ModelArtifact, reference: ReferenceDetector | None, payloads: list[PredictionRequest],
) -> list[tuple[float, AnomalyResponse | None, FeatureContribution | None]]:
    """Score, check, and explain all rows in one pass through each model."""
    inputs = model_inputs(payloads)
    probabilities = artifact.pipeline.predict_proba(inputs)[:, 1]
    anomalies = [None] * len(payloads)
    if reference is not None:
        anomalies = [anomaly_response(reference, float(score)) for score in reference.detector.score(inputs)]
    leading = leading_contributions(artifact, payloads, inputs, probabilities)
    return [(float(value), anomaly, item) for value, anomaly, item in zip(probabilities, anomalies, leading, strict=True)]
