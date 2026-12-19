from pathlib import Path

import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import model_registry, retrain_candidate
from src.data.ai4i import BENCHMARK_SHA256
from src.evaluate_final import FINAL_THRESHOLD
from src.track_experiment import EXPERIMENT_NAME, tracking_uri


@pytest.fixture
def retraining(tmp_path, monkeypatch):
    store = tmp_path / "store"
    revision = "a" * 40
    monkeypatch.setattr(retrain_candidate, "load_dataset", lambda _: (None, BENCHMARK_SHA256))
    monkeypatch.setattr(retrain_candidate, "source_tags", lambda _: {"mlflow.source.git.commit": revision, "source.git_dirty": "false"})

    def train(_data, store, _repository, candidate, *, extra_tags):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(
            EXPERIMENT_NAME, artifact_location=(store / "artifacts").as_uri(),
        )
        run = client.create_run(experiment_id, tags={
            **extra_tags, "model.verification": "passed", "family": candidate or "xgboost",
            "mlflow.source.git.commit": revision, "source.git_dirty": "false",
        })
        client.log_param(run.info.run_id, "dataset_sha256", BENCHMARK_SHA256)
        client.set_terminated(run.info.run_id)
        return run.info.run_id

    def assess(client, run_id, _data):
        run = client.get_run(run_id)
        weak = run.data.tags["family"] == "logistic-regression"
        return {
            "run_id": run_id, "source": f"{run.info.artifact_uri.rstrip('/')}/model", "manifest_sha256": "b" * 64,
            "model_family": run.data.tags["family"], "decision_threshold": FINAL_THRESHOLD,
            "metrics": {"average_precision": 0.38 if weak else 0.76, "true_positives": 21 if weak else 38,
                        "false_positives": 20 if weak else 14},
        }

    monkeypatch.setattr(retrain_candidate, "train_benchmark", train)
    monkeypatch.setattr(model_registry, "assess_run", assess)

    def run(candidate, request_id, **kwargs):
        return retrain_candidate.retrain(Path("benchmark.csv"), store, tmp_path, candidate, request_id, **kwargs)

    return run, store


def test_retraining_evaluation_promotion_and_idempotent_retry(retraining):
    run, store = retraining
    with pytest.raises(ValueError, match="Initialize"):
        run("xgboost", "missing")
    weak = run("logistic-regression", "weak", initialize_champion=True, promote=True)
    assert weak["decision"] == "rejected" and weak["champion_after"] == "1"
    qualified = run("xgboost", "review")
    assert qualified["decision"] == "eligible" and qualified["champion_after"] == "1"
    assert run("xgboost", "review") == qualified
    with pytest.raises(ValueError, match="different retraining configuration"):
        run("xgboost", "review", promote=True)
    promoted = run("xgboost", "promote", promote=True)
    assert promoted["champion_after"] == promoted["model_version"] == "4"
    assert run("xgboost", "promote", promote=True) == promoted
    client = MlflowClient(tracking_uri=tracking_uri(store))
    assert len(client.search_model_versions(f"name = '{model_registry.MODEL_NAME}'")) == 4


def test_interrupted_promotion_reuses_the_registered_candidate(retraining, monkeypatch):
    run, store = retraining
    original = MlflowClient.log_dict

    def interrupt(self, run_id, dictionary, artifact_file):
        if artifact_file == "evidence/retraining/interrupted.json":
            raise OSError("Simulated interruption after promotion")
        return original(self, run_id, dictionary, artifact_file)

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "log_dict", interrupt)
        with pytest.raises(OSError, match="interruption"):
            run("xgboost", "interrupted", initialize_champion=True, promote=True)

    result = run("xgboost", "interrupted", initialize_champion=True, promote=True)
    assert result["gate"]["reconciled_existing_champion"] is True
    assert result["champion_after"] == result["model_version"] == "2"
    client = MlflowClient(tracking_uri=tracking_uri(store))
    assert len(client.search_model_versions(f"name = '{model_registry.MODEL_NAME}'")) == 2
