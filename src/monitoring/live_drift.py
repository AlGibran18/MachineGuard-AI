"""Compare stored predictions with the AI4I training inputs used as the drift reference."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from scipy.stats import wasserstein_distance

from src.api.schemas import DriftFeature, DriftReport, PredictionRecord, PredictionRequest
from src.data.ai4i import BENCHMARK_SHA256
from src.features.schema import CATEGORICAL_FEATURE, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.models.artifacts import ModelArtifact
from src.monitoring.drift import total_variation


REFERENCE_ARTIFACT = "drift/training_reference.json"
REFERENCE_TAG = "drift.reference_sha256"
MINIMUM_PREDICTIONS = 100
WINDOW_PREDICTIONS = 500
SAMPLING_DRAWS = 200
SAMPLING_QUANTILE = 0.95
SCORE = "failure_probability"


def record_drift_reference(client: MlflowClient, run_id: str, training: pd.DataFrame) -> None:
    """Store the training inputs with a checksum on the verified detector run."""
    content = {
        "dataset_sha256": BENCHMARK_SHA256, "rows": len(training),
        "inputs": {column: training[column].tolist() for column in FEATURE_COLUMNS},
    }
    text = json.dumps(content, allow_nan=False)
    client.log_text(run_id, text, REFERENCE_ARTIFACT)
    client.set_tag(run_id, REFERENCE_TAG, sha256(text.encode("utf-8")).hexdigest())


def load_drift_reference(client: MlflowClient, run_id: str) -> pd.DataFrame:
    expected = client.get_run(run_id).data.tags.get(REFERENCE_TAG)
    if not expected:
        raise ValueError("The anomaly detector run has no drift reference.")
    content = Path(client.download_artifacts(run_id, REFERENCE_ARTIFACT)).read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError("The drift reference differs from its recorded checksum.")
    reference = json.loads(content)
    training = pd.DataFrame(reference["inputs"], columns=FEATURE_COLUMNS)
    if reference["dataset_sha256"] != BENCHMARK_SHA256 or len(training) != reference["rows"] or training.empty:
        raise ValueError("The drift reference does not describe the original benchmark.")
    return training


def distances(reference: pd.DataFrame, window: pd.DataFrame) -> dict[str, float]:
    return {
        CATEGORICAL_FEATURE: total_variation(reference[CATEGORICAL_FEATURE], window[CATEGORICAL_FEATURE]),
        **{name: float(wasserstein_distance(reference[name], window[name])) for name in (*NUMERIC_FEATURES, SCORE)},
    }


class DriftMonitor:
    """Hold the training inputs and their scores from the model loaded by the API."""

    def __init__(self, training: pd.DataFrame, artifact: ModelArtifact):
        self.reference = training.assign(**{SCORE: artifact.pipeline.predict_proba(training)[:, 1]})
        self.sampling_limits = lru_cache(maxsize=32)(self._sampling_limits)

    def _sampling_limits(self, size: int) -> dict[str, float]:
        """Estimate how far a random training sample of the same size lies from the full training data."""
        generator = np.random.default_rng(42)
        draws = [
            distances(self.reference, self.reference.iloc[generator.choice(len(self.reference), size, replace=False)])
            for _ in range(SAMPLING_DRAWS)
        ]
        return {name: float(np.quantile([draw[name] for draw in draws], SAMPLING_QUANTILE)) for name in draws[0]}

    def report(self, items: list[PredictionRecord]) -> DriftReport:
        report = DriftReport(
            status="insufficient_data", predictions=len(items), minimum_predictions=MINIMUM_PREDICTIONS,
            window_predictions=WINDOW_PREDICTIONS, reference_observations=len(self.reference),
            first_predicted_at=items[-1].predicted_at if items else None,
            last_predicted_at=items[0].predicted_at if items else None,
            simulated_predictions=sum(item.source == "simulator" for item in items),
        )
        if len(items) < MINIMUM_PREDICTIONS:
            return report
        window = pd.DataFrame(
            [[getattr(item.readings, name) for name in PredictionRequest.model_fields] for item in items],
            columns=FEATURE_COLUMNS,
        ).assign(**{SCORE: [item.failure_probability for item in items]})
        # A window as large as the reference has no sampling variation to compare with.
        measured, limits = distances(self.reference, window), self.sampling_limits(min(len(items), len(self.reference) // 2))
        fields = dict(zip((*FEATURE_COLUMNS, SCORE), (*PredictionRequest.model_fields, SCORE), strict=True))
        return report.model_copy(update={"status": "evaluated", "features": [
            DriftFeature(
                feature=field, metric="total_variation" if column == CATEGORICAL_FEATURE else "wasserstein_1",
                distance=measured[column], sampling_limit=limits[column], exceeds_limit=measured[column] > limits[column],
            ) for column, field in fields.items()
        ]})
