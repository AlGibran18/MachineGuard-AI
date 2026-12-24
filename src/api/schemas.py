"""Public JSON schemas for MachineGuard predictions."""

from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.features.schema import FEATURE_COLUMNS


FLOAT_LIMIT = float(np.finfo(np.float32).max)
INTEGER_LIMIT = int(np.iinfo(np.int64).max)
EXPLANATION_UNAVAILABLE = "The explanation could not be verified against the served prediction."
DETECTOR_UNAVAILABLE = "The verified anomaly detector is unavailable."
REGISTRY_UNAVAILABLE = "The model registry could not be read."
OTHER_MODEL = "The loaded model did not make this prediction, so its explanation is unavailable."
DRIFT_UNAVAILABLE = "The drift reference is unavailable. Prepare the anomaly detector again, then restart the API."

MAX_BATCH_ROWS = 500
GUEST_BATCH_ROWS = 100
Source = Literal["api", "manual", "csv", "simulator"]
# The first character rules out values that a spreadsheet would run as a formula.
MACHINE_NAME = r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$"
MachineId = Annotated[str, Field(pattern=MACHINE_NAME)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    machine_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0, le=FLOAT_LIMIT)
    process_temperature_k: float = Field(gt=0, le=FLOAT_LIMIT)
    rotational_speed_rpm: int = Field(gt=0, le=INTEGER_LIMIT)
    torque_nm: float = Field(ge=0, le=FLOAT_LIMIT)
    tool_wear_min: int = Field(ge=0, le=INTEGER_LIMIT)

    def to_model_input(self) -> pd.DataFrame:
        return model_inputs([self])


def model_inputs(payloads: list[PredictionRequest]) -> pd.DataFrame:
    """Return one row per observation in the input layout of the model."""
    return pd.DataFrame([(
        payload.machine_type,
        payload.air_temperature_k,
        payload.process_temperature_k,
        payload.rotational_speed_rpm,
        payload.torque_nm,
        payload.tool_wear_min,
    ) for payload in payloads], columns=FEATURE_COLUMNS)


class PredictionResponse(BaseModel):
    failure_probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    alert: bool
    decision_threshold: float
    model_run_id: str
    model_version: str | None = None
    prediction_id: str | None = None
    predicted_at: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ready"]
    model_run_id: str
    model_version: str | None = None


class AnomalyResponse(BaseModel):
    """An unsupervised score relative to the AI4I training reference, separate from failure risk."""

    anomaly_score: float = Field(allow_inf_nan=False)
    is_anomaly: bool
    anomaly_threshold: float = Field(allow_inf_nan=False)
    detector_model: str
    detector_version: str
    detector_run_id: str
    reference_dataset_sha256: str

    @model_validator(mode="after")
    def check_decision(self):
        if self.is_anomaly != (self.anomaly_score >= self.anomaly_threshold):
            raise ValueError("The anomaly flag does not match its score and threshold.")
        return self


class FeatureContribution(BaseModel):
    feature: str
    value: str | float | int
    contribution: float = Field(allow_inf_nan=False)


class Explanation(BaseModel):
    """Additive contributions in log-odds. The base and contributions sum to the raw margin."""

    method: Literal["exact_tree_shap", "linear_log_odds"]
    model_family: Literal["xgboost", "logistic-regression"]
    base_margin: float = Field(allow_inf_nan=False)
    raw_margin: float = Field(allow_inf_nan=False)
    contributions: list[FeatureContribution]
    encoded_contributions: dict[str, float]


class ExplainedPrediction(PredictionResponse):
    explanation: Explanation


class ModelAnalysis(BaseModel):
    """A prediction and the explanation computed by the same loaded model."""

    prediction: PredictionResponse
    explanation: Explanation | None = None
    explanation_error: str | None = None


class AnalysisResponse(ModelAnalysis):
    anomaly: AnomalyResponse | None = None
    anomaly_error: str | None = None


class BatchObservation(PredictionRequest):
    machine_id: MachineId | None = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    observations: list[BatchObservation] = Field(min_length=1, max_length=MAX_BATCH_ROWS)
    save: bool = False


class BatchItem(BaseModel):
    """The result of one observation, in request order. The leading contribution has the largest absolute effect."""

    failure_probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    alert: bool
    anomaly_score: float | None = Field(default=None, allow_inf_nan=False)
    is_anomaly: bool | None = None
    leading: FeatureContribution | None = None
    prediction_id: str | None = None


class BatchResponse(BaseModel):
    model_run_id: str
    model_version: str | None = None
    decision_threshold: float
    anomaly_threshold: float | None = None
    detector_version: str | None = None
    saved: bool
    items: list[BatchItem]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    actual_failure: int = Field(ge=0, le=1)
    feedback_source: Literal["demo", "observed"]


class PredictionRecord(PredictionResponse):
    prediction_id: str
    predicted_at: str
    readings: PredictionRequest
    anomaly_score: float | None = Field(default=None, allow_inf_nan=False)
    is_anomaly: bool | None = None
    anomaly_threshold: float | None = None
    detector_version: str | None = None
    detector_run_id: str | None = None
    actual_failure: int | None = None
    feedback_source: Literal["demo", "observed"] | None = None
    feedback_at: str | None = None
    source: Source | None = None
    machine_id: str | None = None


class PredictionDetail(PredictionRecord):
    """A stored prediction with an explanation recomputed by the same model."""

    explanation: Explanation | None = None
    explanation_error: str | None = None


class DriftFeature(BaseModel):
    feature: str
    metric: Literal["total_variation", "wasserstein_1"]
    distance: float
    sampling_limit: float
    exceeds_limit: bool


class DriftReport(BaseModel):
    """Distance between recent predictions and the training data, with the variation expected from sampling."""

    status: Literal["evaluated", "insufficient_data"]
    predictions: int
    minimum_predictions: int
    window_predictions: int
    reference_observations: int
    first_predicted_at: str | None = None
    last_predicted_at: str | None = None
    simulated_predictions: int = 0
    features: list[DriftFeature] = []


class GateEvidence(BaseModel):
    """The latest promotion gate decision recorded for a registry version."""

    path: str
    operation: str
    decision: str
    evaluated_at: str
    compared_with: str | None = None
    replaced_version: str | None = None
    false_positive_budget: int
    reasons: list[str] = []
    metrics: dict[str, float]
    champion_metrics: dict[str, float] | None = None


class VersionDetail(BaseModel):
    version: str
    run_id: str
    status: str
    model_family: str | None = None
    previous_champion: str | None = None
    decision_threshold: float | None = None
    source_commit: str | None = None
    dataset_sha256: str | None = None
    manifest_sha256: str | None = None
    metrics: dict[str, float]
    evidence: GateEvidence | None = None
    evidence_error: str | None = None


class PromotionDecision(BaseModel):
    action: Literal["promote", "rollback"]
    state: Literal["pending", "applied", "interrupted"]
    recorded_at: str
    promotion_id: str | None = None
    model_version: str | None = None


class RolloutReview(BaseModel):
    percentage: int
    run_id: str
    rollout_id: str


class SourcePromotion(BaseModel):
    """Approval and final promotion state of one feedback source."""

    source: Literal["demo", "observed"]
    registry_model: str
    status: Literal["none", "approved", "production", "pending", "inconsistent"]
    approved_version: str | None = None
    production_version: str | None = None
    promotion_id: str | None = None
    approval_run_id: str | None = None
    reviews: list[RolloutReview] = []
    decisions: list[PromotionDecision] = []


class ServedModel(BaseModel):
    run_id: str
    version: str | None = None
    model_family: str | None = None
    decision_threshold: float
    source_commit: str | None = None
    dataset_sha256: str | None = None
    metrics: dict[str, float]


class DetectorDeployment(BaseModel):
    model: str
    version: str
    run_id: str
    anomaly_threshold: float


class RegisteredVersion(BaseModel):
    version: str
    run_id: str | None
    status: str


class RegistryState(BaseModel):
    model: str
    champion: str | None
    versions: list[RegisteredVersion]


class DeploymentResponse(BaseModel):
    """The model loaded by this API with the current registry state."""

    api_version: str
    image_revision: str | None = None
    model: ServedModel
    detector: DetectorDeployment | None = None
    registry: RegistryState | None = None
    registry_error: str | None = None


class PredictionHistory(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PredictionRecord]


class MachinePoint(BaseModel):
    predicted_at: str
    failure_probability: float
    alert: bool
    is_anomaly: bool | None = None


class MachineStatus(BaseModel):
    """The newest prediction of one named machine with its recent scores, oldest first."""

    machine_id: str
    latest: PredictionRecord
    trend: list[MachinePoint]


class QualityGroup(BaseModel):
    model_run_id: str
    model_version: str | None
    feedback_source: Literal["demo", "observed"]
    decision_threshold: float
    observations: int
    failures: int
    status: Literal["evaluated", "insufficient_classes"]
    metrics: dict[str, float | int | None]


class QualityReport(BaseModel):
    total_predictions: int
    labeled_predictions: int
    unlabeled_predictions: int
    groups: list[QualityGroup]
