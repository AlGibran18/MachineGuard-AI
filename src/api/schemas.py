"""Public JSON schemas for MachineGuard predictions."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.features.schema import FEATURE_COLUMNS


FLOAT_LIMIT = float(np.finfo(np.float32).max)
INTEGER_LIMIT = int(np.iinfo(np.int64).max)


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


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    actual_failure: int = Field(ge=0, le=1)
    feedback_source: Literal["demo", "observed"]


class PredictionRecord(PredictionResponse):
    prediction_id: str
    predicted_at: str
    readings: PredictionRequest
    actual_failure: int | None = None
    feedback_source: Literal["demo", "observed"] | None = None
    feedback_at: str | None = None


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
