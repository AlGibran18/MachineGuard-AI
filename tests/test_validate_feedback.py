import csv
import hashlib

import pandas as pd
import pytest

pytest.importorskip("pydantic")

from src import validate_feedback
from src.data.ai4i import BENCHMARK_SHA256
from src.export_feedback import METADATA
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN


def row(index, *, label=0, source="observed", torque=20.0):
    return ["L", 300.0, 310.0, 1500, torque, 5, label, f"{index:032x}",
            "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00", source,
            "a" * 32, "1", 0.8, 0.5, True]


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    data = pd.DataFrame([["L", 300.0, 310.0, 1500, 20.0, 5]], columns=list(FEATURE_COLUMNS))
    monkeypatch.setattr(validate_feedback, "load_dataset", lambda _: (data, BENCHMARK_SHA256))
    return tmp_path / "benchmark.csv"


def write_export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*FEATURE_COLUMNS, TARGET_COLUMN, *METADATA])
        writer.writerows(rows)


def test_feedback_review_checks_distinct_classes_and_benchmark_overlap(tmp_path, benchmark):
    path = tmp_path / "observed.csv"
    write_export(path, [row(1, torque=21), row(2, label=1, torque=22)])
    report = validate_feedback.qualify_feedback(path, benchmark, min_rows=2, min_per_class=1)
    assert report["status"] == "ready_for_review"
    assert report["class_counts"] == {"0": 1, "1": 1}
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    write_export(path, [row(1), row(2, label=1), row(3, label=1)])
    report = validate_feedback.qualify_feedback(path, benchmark, min_rows=2, min_per_class=1)
    assert report["status"] == "review_required"
    assert report["duplicate_predictor_rows"] == 2
    assert report["benchmark_overlap_rows"] == 3
    assert report["conflicting_predictor_groups"] == 1


def test_feedback_review_rejects_invalid_exports_and_keeps_demo_separate(tmp_path, benchmark):
    path = tmp_path / "feedback.csv"
    write_export(path, [row(1, source="demo", torque=21), row(2, label=1, source="demo", torque=22)])
    report = validate_feedback.qualify_feedback(path, benchmark, min_rows=2, min_per_class=1)
    assert report["status"] == "review_required" and report["feedback_source"] == "demo"
    with pytest.raises(ValueError, match="checksum"):
        validate_feedback.qualify_feedback(path, benchmark, expected_sha256="0" * 64)
    write_export(path, [row(1), row(2, source="demo")])
    with pytest.raises(ValueError, match="separately"):
        validate_feedback.qualify_feedback(path, benchmark)
    write_export(path, [row(1), row(1)])
    with pytest.raises(ValueError, match="Duplicate prediction ID"):
        validate_feedback.qualify_feedback(path, benchmark)
    broken = row(2)
    broken[-1] = False
    write_export(path, [broken])
    with pytest.raises(ValueError, match="inconsistent"):
        validate_feedback.qualify_feedback(path, benchmark)
