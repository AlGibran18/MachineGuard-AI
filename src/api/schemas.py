"""Public JSON schemas for MachineGuard predictions."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.features.schema import FEATURE_COLUMNS


FLOAT_LIMIT = float(np.finfo(np.float32).max)
INTEGER_LIMIT = int(np.iinfo(np.int64).max)
EXPLANATION_UNAVAILABLE = "The explanation could not be verified against the served prediction."
DETECTOR_UNAVAILABLE = "The verified anomaly detector is unavailable."
REGISTRY_UNAVAILABLE = "The model registry could not be read."


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    machine_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0, le=FLOAT_LIMIT)
    process_temperature_k: float = Field(gt=0, le=FLOAT_LIMIT)
    rotational_speed_rpm: int = Field(gt=0, le=INTEGER_LIMIT)
    torque_nm: float = Field(ge=0, le=FLOAT_LIMIT)
    tool_wear_min: int = Field(ge=0, le=INTEGER_LIMIT)

    def to_model_input(self) -> pd.DataFrame:
        return pd.DataFrame([(
            self.machine_type,
            self.air_temperature_k,
            self.process_temperature_k,
            self.rotational_speed_rpm,
            self.torque_nm,
            self.tool_wear_min,
        )], columns=FEATURE_COLUMNS)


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
    actual_failure: int | None = None
    feedback_source: Literal["demo", "observed"] | None = None
    feedback_at: str | None = None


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
