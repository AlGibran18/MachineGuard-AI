# Local experiment tracking with MLflow

Phase 5B records the fixed XGBoost benchmark in the `MachineGuard AI / AI4I benchmark` experiment. Run metadata is stored in a local SQLite database at `mlruns/tracking.db`. The DVC pointer and model card are stored under `mlruns/artifacts/`. Keep the store private when forwarding its port in Codespaces.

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
| Evidence | Copies of the [DVC pointer](../data/raw/ai4i2020.csv.dvc) and [model card](../reports/XGBOOST_MODEL_CARD.md) |

The command verifies the original dataset and DVC pointer, fits the existing classifier on the original training partition, and scores validation and test at the frozen threshold. This replays the recorded benchmark. The test set remains reserved for fixed-protocol scoring under the [evaluation protocol](PREPROCESSING.md#evaluation-protocol).

## Reopen a run

Start the local MLflow UI from the repository root using the same virtual environment. If you used `--store`, point the backend URI to that directory's `tracking.db`.

```bash
mlflow server --backend-store-uri sqlite:///mlruns/tracking.db --host 127.0.0.1 --port 5000
```

Open the [local tracking UI](http://127.0.0.1:5000), or open port 5000 from the Codespaces **Ports** panel with private visibility. Select the `MachineGuard AI / AI4I benchmark` experiment and match the run ID printed by the command. Inspect the metric prefixes and the `evidence` folder. Each execution creates its own run, so repeated runs can be compared in the same database.

The expected reference is validation AP 0.7602 and final test AP 0.7510, with 37 test detections and 14 false alarms. The [model card](../reports/XGBOOST_MODEL_CARD.md#final-test-results) documents the benchmark's limits. Packaging the fitted pipeline for reuse is the next [roadmap milestone](MLOPS_ROADMAP.md).
