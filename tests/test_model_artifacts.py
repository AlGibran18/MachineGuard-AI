import json

import numpy as np
import pandas as pd
import pytest

from src.models.boosting import build_raw_xgboost, build_xgboost


# The registry must still load version 1.0 models, which use the six raw inputs, after a rollback.
@pytest.mark.parametrize("build", [build_xgboost, build_raw_xgboost])
def test_round_trip_and_checksum(tmp_path, build):
    pytest.importorskip("mlflow")
    from src.models.artifacts import (
        MANIFEST_NAME,
        MODEL_FILE,
        ModelSnapshot,
        save_model_bundle,
        verify_model_bundle,
    )

    rows = np.arange(48)
    features = pd.DataFrame({
        "Type": np.resize(["L", "M", "H"], len(rows)),
        "Air temperature [K]": 298 + rows * 0.01,
        "Process temperature [K]": 308 + rows * 0.02,
        "Rotational speed [rpm]": 1300 + rows * 3,
        "Torque [Nm]": 20 + rows * 0.4,
        "Tool wear [min]": rows,
    })
    labels = pd.Series((rows % 4 == 0).astype(int))
    validation = features.iloc[32:]
    model = build().fit(features.iloc[:32], labels.iloc[:32])
    probabilities = model.predict_proba(validation)
    snapshot = ModelSnapshot(model, validation, probabilities, tmp_path / "synthetic.csv")
    bundle = tmp_path / "model"
    dataset_sha256 = "a" * 64
    params = {"dataset_sha256": dataset_sha256, "split_seed": 42, "decision_threshold": 0.2691360414028168}
    tags = {
        "mlflow.source.git.commit": "b" * 40,
        "source.git_dirty": "false",
        "dataset.dvc_pointer": "data/raw/ai4i2020.csv.dvc",
        "dataset.dvc_md5": "c" * 32,
    }
    digest = save_model_bundle(bundle, snapshot, "test-run", params, tags)

    result = verify_model_bundle(bundle, digest, "test-run", dataset_sha256, validation)
    manifest = json.loads((bundle / MANIFEST_NAME).read_bytes())
    assert result["validation_rows"] == result["matching_decisions"] == len(validation)
    assert result["max_absolute_score_difference"] <= 1e-8
    assert manifest["git_commit"] == tags["mlflow.source.git.commit"]
    assert MODEL_FILE in manifest["files_sha256"]

    with (bundle / MODEL_FILE).open("ab") as modified:
        modified.write(b"changed")
    with pytest.raises(ValueError, match="bundle file differs"):
        verify_model_bundle(bundle, digest, "test-run", dataset_sha256, validation)
