import csv
import hashlib
import json

import pandas as pd
import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline

from src import train_feedback, validate_feedback
from src.data.ai4i import BENCHMARK_SHA256
from src.data.feedback_snapshots import create_snapshot, load_snapshot
from src.export_feedback import METADATA
from src.features.preprocessing import build_preprocessor, split_dataset
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_registry import MODEL_NAME
from src.track_experiment import tracking_uri


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    data = pd.DataFrame([["L", 300.0, 310.0, 1500, 20.0, 5]], columns=FEATURE_COLUMNS)
    monkeypatch.setattr(validate_feedback, "load_dataset", lambda _: (data, BENCHMARK_SHA256))
    monkeypatch.setattr(train_feedback, "source_tags", lambda _: {
        "mlflow.source.git.commit": "a" * 40, "source.git_dirty": "false"})
    return tmp_path / "benchmark.csv"


def fixture_rows(source="demo"):
    return [["L", 333.0, 343.0, 1500, 5 + i / 100 + 80 * (i % 2), 5, i % 2, f"{i:032x}",
             "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00", source,
             "a" * 32, "1", 0.8, 0.5, True] for i in range(160)]


def write_export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*FEATURE_COLUMNS, TARGET_COLUMN, *METADATA])
        writer.writerows(rows)


def test_snapshot_immutable_deduplicated_and_verified(tmp_path, benchmark):
    export = tmp_path / "feedback.csv"
    rows = fixture_rows()
    duplicate = rows[0].copy()
    duplicate[7] = "b" * 32
    write_export(export, rows + [duplicate])
    store = tmp_path / "snapshots"
    manifest = create_snapshot(export, store, benchmark)
    snapshot_id = manifest["snapshot_id"]
    assert snapshot_id == hashlib.sha256(export.read_bytes()).hexdigest()
    assert create_snapshot(export, store, benchmark) == manifest
    assert manifest["qualification"]["duplicate_predictor_rows"] == 1
    _, unique_rows = load_snapshot(store, snapshot_id, benchmark)
    assert len(unique_rows) == 160
    data = pd.DataFrame(unique_rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])
    split = split_dataset(data)
    sets = [set(part.X.itertuples(index=False, name=None)) for part in (split.train, split.validation, split.test)]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 160
    write_export(export, list(reversed(rows)))
    other_id = create_snapshot(export, store, benchmark)["snapshot_id"]
    assert other_id != snapshot_id
    assert load_snapshot(store, other_id, benchmark)[1] == unique_rows
    (store / snapshot_id / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        load_snapshot(store, snapshot_id, benchmark)
    (store / other_id / "feedback.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        create_snapshot(export, store, benchmark)


@pytest.mark.parametrize("problem", ["insufficient", "conflict", "overlap", "mixed"])
def test_snapshot_rejects_unqualified_feedback(tmp_path, benchmark, problem):
    rows = fixture_rows("observed")
    if problem == "insufficient":
        rows = rows[:10]
    elif problem == "conflict":
        altered = rows[0].copy()
        altered[6:8] = [1, "b" * 32]
        rows.append(altered)
    elif problem == "overlap":
        rows[0][:6] = ["L", 300.0, 310.0, 1500, 20.0, 5]
    else:
        rows[0][10] = "demo"
    export = tmp_path / "feedback.csv"
    write_export(export, rows)
    with pytest.raises(ValueError):
        create_snapshot(export, tmp_path / "snapshots", benchmark)


def test_training_verified_eligible_and_rejected_without_champion_change(tmp_path, benchmark, monkeypatch):
    export = tmp_path / "demo.csv"
    write_export(export, fixture_rows())
    snapshots, tracking = tmp_path / "snapshots", tmp_path / "tracking"
    snapshot_id = create_snapshot(export, snapshots, benchmark)["snapshot_id"]
    args = snapshot_id, snapshots, benchmark, tracking, tmp_path
    with pytest.raises(ValueError, match="allow-demo"):
        train_feedback.train_feedback(*args)
    with pytest.raises(ValueError, match="experiment scope"):
        train_feedback.train_feedback(*args, allow_demo=True, observed_review="review-1")
    report = train_feedback.train_feedback(*args, allow_demo=True)
    assert report["decision"] == "eligible"
    assert report["artifact_verification"] == "passed"
    assert report["model_version"] == "1"
    assert sum(part["rows"] for part in report["partitions"].values()) == 160
    client = MlflowClient(tracking_uri=tracking_uri(tracking))
    run = client.get_run(report["run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.params["dataset_sha256"] == snapshot_id
    assert client.get_registered_model(report["registry_model"]).aliases == {}
    assert not client.search_registered_models(f"name = '{MODEL_NAME}'")
    evidence = client.download_artifacts(report["run_id"], "evidence/feedback-evaluation.json")
    with open(evidence, encoding="utf-8") as file:
        assert json.load(file) == report

    monkeypatch.setattr(train_feedback, "build_xgboost", lambda: make_pipeline(
        build_preprocessor(), DummyClassifier(strategy="prior")))
    rejected = train_feedback.train_feedback(*args, allow_demo=True)
    assert rejected["decision"] == "rejected"
    assert rejected["model_version"] is None and rejected["gate_failures"]
    assert len(client.search_model_versions(f"name = '{report['registry_model']}'")) == 1


def test_observed_training_requires_review(tmp_path, benchmark):
    export = tmp_path / "observed.csv"
    write_export(export, fixture_rows("observed"))
    snapshots = tmp_path / "snapshots"
    snapshot_id = create_snapshot(export, snapshots, benchmark)["snapshot_id"]
    with pytest.raises(ValueError, match="observed-review"):
        train_feedback.train_feedback(snapshot_id, snapshots, benchmark, tmp_path / "tracking", tmp_path)
    with pytest.raises(ValueError, match="observed-review"):
        train_feedback.train_feedback(snapshot_id, snapshots, benchmark, tmp_path / "tracking", tmp_path,
                                      allow_demo=True, observed_review="review-1")
    tracking = tmp_path / "tracking"
    eligible = train_feedback.train_feedback(snapshot_id, snapshots, benchmark, tracking, tmp_path,
                                             candidate="logistic-regression", observed_review="review-1")
    assert eligible["decision"] == "eligible"
    assert eligible["registry_model"] == train_feedback.MODEL_NAMES["observed"]
    client = MlflowClient(tracking_uri=tracking_uri(tracking))
    run = client.get_run(eligible["run_id"])
    assert run.data.params["observed_review"] == "review-1"
    assert not client.search_registered_models(f"name = '{train_feedback.MODEL_NAMES['demo']}'")
