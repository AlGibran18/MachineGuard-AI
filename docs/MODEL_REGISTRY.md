# MLflow model registry and promotion gate

MachineGuard registers verified benchmark runs under `machineguard-ai4i-failure` in the same local MLflow SQLite store used for experiment tracking. Each model version retains its originating run ID, artifact source, model family, and manifest SHA-256. The `champion` alias identifies the selected registry version. Any other registered version can be evaluated as a challenger.

The registry CLI serializes changes for a local store. Registration reuses an existing version for the same verified run. Before registration, promotion, or rollback, the CLI reloads the checksummed model, verifies its validation predictions, and checks data lineage and the fixed split seed. Promotion also checks the registry version's artifact source and manifest digest against its run.

## Validation quality gate

All decisions use the original AI4I CSV, seed 42, and the same 1,500 validation observations (51 recorded failures). Candidate training uses the training partition and selects its threshold using the validation false-alarm budget. The final test partition stays reserved for the fixed benchmark evaluation.

| Metric | Candidate acceptance rule |
| --- | --- |
| Average Precision | At least the champion's validation AP |
| Detected failures (recall) | At least as many detected validation failures as the champion |
| False alarms | At most 20 validation false positives |

The gate recalculates these metrics from the loaded model and labels. It records the scores, threshold, run identity, compared version, reasons, and evidence location in MLflow. An eligible candidate can take the `champion` alias, and an equally performing independently recorded model can pass. A rejected candidate remains in the registry with its evaluation evidence. Every promotion records the previous alias target, and rollback verifies that recorded model again before moving the alias.

The gate provides a repeatable decision for the synthetic AI4I benchmark. Production model acceptance requires representative labeled observations and a separately defined deployment evaluation.

## Run the registry workflow in Codespaces

Follow the [MLflow setup](EXPERIMENT_TRACKING.md#record-a-run) and restore the verified CSV. The commands below use the default `mlruns` directory. Supply `--store PATH` to both tracking and registry commands for a different local store.

### Register the initial champion

```bash
python -m src.track_experiment
python -m src.model_registry register --run-id BASELINE_RUN_ID
python -m src.model_registry bootstrap --version BASELINE_VERSION
python -m src.model_registry status
```

Replace the placeholders with the run ID and model version returned in JSON. You can register a previously recorded, finished XGBoost benchmark run if its verified model and lineage are still present. Bootstrap requires the fixed XGBoost threshold and a valid false-alarm budget. Initialize the champion once per registry.

### Evaluate a challenger

```bash
python -m src.track_experiment --candidate logistic-regression
python -m src.model_registry register --run-id CANDIDATE_RUN_ID
python -m src.model_registry promote --version CANDIDATE_VERSION
python -m src.model_registry status
```

The Logistic Regression reference is expected to fail the gate because its validation ranking and detection counts trail the initial XGBoost model. Its model bundle uses the existing Skops trusted-type policy. The promotion command returns exit code 1 with a JSON rejection report. Use `--candidate xgboost` to record an independent validation-only XGBoost candidate and repeat registration and promotion. This candidate exercises an eligible, equal-performance result in CI.

Use `python -m src.model_registry evaluate --version CANDIDATE_VERSION` to record the same quality-gate evidence while keeping the selected champion. The [automated retraining pipeline](AUTOMATED_RETRAINING.md) coordinates training, registration, evaluation, and optional explicit promotion.

### Move from a version 1.0 champion

A registry created with version 1.0 keeps its champion after an update. Record the current model as a candidate, register it, and promote it through the gate. In an isolated registry created with version 1.0, the candidate passed with a validation AP of 0.8442 against 0.7602, 45 detections against 38, and 17 false alarms.

```bash
python -m src.track_experiment --candidate xgboost
python -m src.model_registry register --run-id CANDIDATE_RUN_ID
python -m src.model_registry promote --version CANDIDATE_VERSION
```

The version 1.0 model remains registered, and `rollback` restores it with its own threshold and six-input explanations. The current API can serve that run directly. [Explicit-run API](INFERENCE_API.md)

The Compose launcher is stricter. It deploys a registry champion only when the run was recorded under the source revision of the image. To serve the version 1.0 model with Compose, use the version 1.0 image and its commit. Bootstrap accepts only the current benchmark threshold, so a new registry starts with the current model.

### Roll back the champion

```bash
python -m src.model_registry rollback
python -m src.model_registry status
```

The command uses the recorded previous champion version and revalidates its artifact before moving the alias. Follow the [registry-driven deployment guide](REGISTRY_DEPLOYMENT.md) to deploy the champion from the Compose model volume using the verified release image. The [explicit-run inference API](INFERENCE_API.md) is also available for local model runs.

## Inspect model versions and decisions

Start the [local MLflow UI](EXPERIMENT_TRACKING.md#reopen-a-run) and open the registered model. The model versions show their run IDs and tags. The `machineguard.latest_gate_evidence` tag points to a JSON artifact under the corresponding run's `evidence/registry/` directory. Each gate invocation records a separate evidence file before changing the alias. Operate the local registry through the CLI to preserve its lineage, validation and serialized changes.

GitHub Actions exercises bootstrap, Logistic Regression rejection, XGBoost promotion, and rollback on the authentic AI4I dataset. The workflow uploads the decision reports and final registry status as `model-registry-<commit>`.

See the [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry) for model versions and aliases.
