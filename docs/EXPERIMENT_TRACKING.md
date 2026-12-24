# Local experiment tracking with MLflow

Phase 5B records the fixed XGBoost benchmark in the `MachineGuard AI / AI4I benchmark` experiment. Phase 5C packages and verifies the fitted model in that same run. Run metadata is stored in a local SQLite database at `mlruns/tracking.db`. The run files live under `mlruns/artifacts/`, which stays outside Git. Keep the store private when forwarding its port in Codespaces.

## Record a run

Run these commands from the repository root in Codespaces. Use Python 3.12.

```bash
python -m venv .venv-mlflow
source .venv-mlflow/bin/activate
python -m pip install -r requirements.txt -r requirements-mlflow.txt
python -m src.data.restore_ai4i
python -m src.track_experiment
```

On Windows PowerShell, activate the environment with `.\.venv-mlflow\Scripts\Activate.ps1`. Use `--store PATH` to keep the database and artifacts under a different directory. The command prints the run ID and the SQLite tracking URI as JSON. Use a committed checkout when you want a clean source revision recorded for comparison.

| Run details | What MLflow records |
| --- | --- |
| Data lineage | Original CSV SHA-256, DVC pointer path, and DVC object MD5 |
| Code lineage | Git commit and a flag identifying a dirty working tree |
| Parameters | Fixed XGBoost configuration, split seed, exact validation-selected threshold, and runtime versions |
| Metrics | `validation_` and `test_` metrics and counts at the same threshold |
| Evidence | Copies of the [DVC pointer](../data/raw/ai4i2020.csv.dvc) and [model card](../reports/XGBOOST_MODEL_CARD.md), plus the reload verification report |
| Model | Fitted preprocessing and XGBoost, with a feature signature, manifest, and validation references |

The command verifies the original dataset and DVC pointer, fits the existing classifier on the original training partition, and scores validation and test at the frozen threshold. This replays the recorded benchmark. The test set remains reserved for fixed-protocol scoring under the [evaluation protocol](PREPROCESSING.md#evaluation-protocol).

MLflow sends anonymous usage telemetry by default. The application image disables it. For local commands, set `MLFLOW_DISABLE_TELEMETRY=true` in the shell before you run them.

## Verify a saved model

Use the run ID from `track_experiment`. Pass the same `--store` or `--data` paths to the verifier if you supplied them when recording the run.

```bash
python -m src.verify_model_artifact --run-id RUN_ID
```

| Path in the MLflow run | Contents |
| --- | --- |
| `model/model.skops` | Fitted preprocessing and classifier. MLflow also saves the model signature and environment files in `model/`. |
| `model/manifest.json` | Run ID, Git commit and working-tree status, DVC pointer and MD5, CSV SHA-256, split seed, feature names and types, dependency versions, alert threshold, and SHA-256 digests for the bundle files. The run tag `model.manifest_sha256` records the manifest digest. |
| `model/validation_reference.json` | Validation row indices, original failure scores, and alert decisions. The verifier reconstructs the inputs from the verified CSV. |
| `evidence/model_verification.json` | Row count, matching decision count, maximum absolute score difference, and the score tolerances. |

The verifier checks the file digests and validation row order before loading the Skops artifact. Scores must match within `rtol=1e-6` and `atol=1e-8`. Every alert decision must match exactly at the frozen threshold of `0.16947101056575775`, with an alert raised when the score meets or exceeds the threshold. The benchmark reproduced all 1,500 validation scores with a maximum absolute difference of 0.0 and matched all 1,500 alert decisions.

The tracking command runs this verification in a separate Python process. If verification succeeds, MLflow records `model.verification=passed` and finishes the run. If verification fails, MLflow marks the run as failed. Runs recorded before Phase 5C need to be reproduced with the updated command to obtain a model artifact.

## Reopen a run

Start the local MLflow UI from the repository root using the same virtual environment. If you used `--store`, point the backend URI to that directory's `tracking.db`.

```bash
mlflow server --backend-store-uri sqlite:///mlruns/tracking.db --host 127.0.0.1 --port 5000
```

Open the [local tracking UI](http://127.0.0.1:5000), or open port 5000 from the Codespaces **Ports** panel with private visibility. Select the `MachineGuard AI / AI4I benchmark` experiment and match the run ID printed by the command. Inspect the metric prefixes and the `evidence` and `model` folders. Each execution creates its own run, so repeated runs can be compared in the same database.

The expected reference is validation AP 0.8442 and final test AP 0.8226, with 44 test detections and 11 false alarms. The [model card](../reports/XGBOOST_MODEL_CARD.md#final-test-results) documents the benchmark's limits.

Use `python -m src.track_experiment --candidate logistic-regression` or `--candidate xgboost` to record validation-only challenger runs for [model registration and promotion](MODEL_REGISTRY.md). Candidate runs save verified artifacts and use the validation-selected threshold under the false-alarm budget.

The [automated retraining pipeline](AUTOMATED_RETRAINING.md) also records request IDs, configurations, candidate versions, and gate results in the same MLflow store.
