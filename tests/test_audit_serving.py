import copy
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("mlflow")

from src.api.schemas import PredictionRequest
from src.audit_serving import api_readings, compare_batch, compare_responses, process_memory, summarize_latency
from src.features.schema import FEATURE_COLUMNS


MARGINS = np.array([-2.0, 1.0])
INPUTS = pd.DataFrame([("L", 298.1, 308.6, 1551, 42.8, 0), ("M", 303.4, 311.7, 1353, 44.1, 192)], columns=FEATURE_COLUMNS)
MODEL = SimpleNamespace(failure_probabilities=expit(MARGINS), threshold=0.5)
REFERENCE = SimpleNamespace(
    run_id="detector", version="1",
    detector=SimpleNamespace(threshold=0.6, score=lambda inputs: np.array([0.4, 0.7])),
)


def served():
    return [
        {
            "prediction": {"failure_probability": float(expit(margin)), "alert": bool(margin > 0), "model_run_id": "model"},
            "explanation": {"base_margin": 0.5, "contributions": [{"contribution": margin - 0.5}], "raw_margin": margin},
            "anomaly": {
                "anomaly_score": score, "is_anomaly": score > 0.6, "detector_run_id": "detector", "detector_version": "1",
            },
        }
        for margin, score in zip(MARGINS.tolist(), (0.4, 0.7))
    ]


def test_readings_follow_the_public_request_schema():
    readings = api_readings(INPUTS)
    restored = pd.concat([PredictionRequest(**reading).to_model_input() for reading in readings], ignore_index=True)
    pd.testing.assert_frame_equal(restored, INPUTS)


def test_matching_responses_are_summarized():
    result = compare_responses(served(), MODEL, REFERENCE, INPUTS, "model")
    assert (result["observations"], result["failure_alerts"], result["anomaly_flags"]) == (2, 1, 1)
    assert result["max_failure_score_difference"] == result["max_anomaly_score_difference"] == 0


@pytest.mark.parametrize(("section", "field", "value", "check"), [
    ("prediction", "failure_probability", 0.9, "failure_scores"),
    ("prediction", "alert", False, "failure_alerts"),
    ("prediction", "model_run_id", "other", "model_identity"),
    ("explanation", "raw_margin", 3.0, "explanations"),
    ("explanation", "base_margin", 0.9, "explanations"),
    ("anomaly", "anomaly_score", 0.9, "anomaly_scores"),
    ("anomaly", "is_anomaly", False, "anomaly_flags"),
    ("anomaly", "detector_version", "2", "detector_identity"),
])
def test_one_different_response_fails_the_audit(section, field, value, check):
    responses = copy.deepcopy(served())
    responses[1][section][field] = value
    with pytest.raises(ValueError, match=check):
        compare_responses(responses, MODEL, REFERENCE, INPUTS, "model")


def test_incomplete_responses_fail_the_audit():
    with pytest.raises(ValueError, match="every validation observation"):
        compare_responses(served()[:1], MODEL, REFERENCE, INPUTS, "model")
    responses = served()
    del responses[1]["anomaly"]
    with pytest.raises(ValueError, match="row 1 has no anomaly"):
        compare_responses(responses, MODEL, REFERENCE, INPUTS, "model")


def test_latency_percentiles_and_missing_process():
    assert summarize_latency([value / 1000 for value in range(1, 101)]) == {"p50_ms": 50.5, "p95_ms": 95.05, "p99_ms": 99.01}
    if os.path.exists("/proc/self/status"):
        memory = process_memory(os.getpid())
        assert 0 < memory["current_mib"] <= memory["peak_mib"]
    assert process_memory(2**30) is None


def test_batch_results_must_equal_single_responses_exactly():
    singles = served()
    items = [{**{name: item["prediction"][name] for name in ("failure_probability", "alert")},
              **{name: item["anomaly"][name] for name in ("anomaly_score", "is_anomaly")},
              "leading": item["explanation"]["contributions"][0], "prediction_id": None} for item in singles]
    batches = [{"model_run_id": "model", "items": [item]} for item in items]
    assert compare_batch(batches, singles) == {"observations": 2, "requests": 2, "exact_matches": 2}
    with pytest.raises(ValueError, match="every validation observation"):
        compare_batch(batches[:1], singles)
    items[1]["anomaly_score"] += 1e-12
    with pytest.raises(ValueError, match="row 1"):
        compare_batch(batches, singles)
