import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("pydantic")

from src.api.schemas import FeedbackRequest, PredictionRequest, PredictionResponse
from src.export_feedback import export_feedback
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.monitoring.feedback import FeedbackStore


def test_export_feedback_separates_sources_and_preserves_model_lineage(tmp_path):
    store = FeedbackStore(tmp_path / "predictions.sqlite3")
    store.initialize()
    readings = PredictionRequest(machine_type="L", air_temperature_k=300.0, process_temperature_k=310.0,
                                 rotational_speed_rpm=1350, torque_nm=40.0, tool_wear_min=100)
    base = PredictionResponse(failure_probability=0.75, alert=True, decision_threshold=0.5, model_run_id="run-a", model_version="1")
    first = store.record(readings, base)
    second = store.record(readings, base.model_copy(update={"model_run_id": "run-b", "model_version": "2"}))
    third = store.record(readings, base)
    demo = FeedbackRequest(actual_failure=1, feedback_source="demo")
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: store.label(first.prediction_id, demo), range(2)))
    assert results[0] == results[1]
    store.label(second.prediction_id, FeedbackRequest(actual_failure=0, feedback_source="demo"))
    store.label(third.prediction_id, FeedbackRequest(actual_failure=1, feedback_source="observed"))
    assert len(store.quality().groups) == 3

    destination = tmp_path / "feedback.csv"
    report = export_feedback(store.path, "demo", destination)
    with destination.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames[:7] == [*FEATURE_COLUMNS, TARGET_COLUMN]
        rows = list(reader)
    assert [row["prediction_id"] for row in rows] == [first.prediction_id, second.prediction_id]
    assert [row["model_version"] for row in rows] == ["1", "2"]
    assert [row[TARGET_COLUMN] for row in rows] == ["1", "0"]
    assert report["sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        export_feedback(store.path, "observed", destination)
