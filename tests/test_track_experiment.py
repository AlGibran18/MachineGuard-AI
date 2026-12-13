from pathlib import Path

import pytest


def test_reopen_run(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from src.track_experiment import EXPERIMENT_NAME, record_run, tracking_uri

    store = tmp_path / "mlflow store"
    model_card = tmp_path / "XGBOOST_MODEL_CARD.md"
    model_card.write_text("# Benchmark model card\n", encoding="utf-8")
    pointer = tmp_path / "ai4i2020.csv.dvc"
    pointer.write_text("outs: []\n", encoding="utf-8")
    params = {"dataset_sha256": "a" * 64, "decision_threshold": 0.2691360414028168}
    metrics = {"validation_average_precision": 0.76, "test_average_precision": 0.75}
    tags = {"mlflow.source.git.commit": "b" * 40, "source.git_dirty": "false"}

    first_id = record_run(store, params, metrics, tags, (model_card, pointer))
    second_id = record_run(store, params, metrics, tags, (model_card, pointer))

    client = mlflow.MlflowClient(tracking_uri=tracking_uri(store))
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs([experiment.experiment_id])
    assert {run.info.run_id for run in runs} == {first_id, second_id}
    first = client.get_run(first_id)
    assert first.info.status == "FINISHED"
    assert first.data.params == {key: str(value) for key, value in params.items()}
    assert first.data.metrics == metrics
    assert first.data.tags["mlflow.source.git.commit"] == tags["mlflow.source.git.commit"]
    assert {artifact.path for artifact in client.list_artifacts(first_id, "evidence")} == {
        "evidence/XGBOOST_MODEL_CARD.md",
        "evidence/ai4i2020.csv.dvc",
    }
    downloaded = Path(client.download_artifacts(first_id, "evidence/XGBOOST_MODEL_CARD.md"))
    assert downloaded.read_bytes() == model_card.read_bytes()
