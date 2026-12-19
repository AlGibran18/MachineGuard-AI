# Automated retraining and feedback data readiness

The retraining pipeline coordinates the existing AI4I data validation, supervised training, independent artifact verification, MLflow registration, and validation quality gate. Each request records its dataset digest, source commit, model family, requested promotion mode, optional feedback review checksum, model run and version, and resulting gate report.

The current benchmark registry uses the original DVC-tracked AI4I data and fixed split seed. Candidate fitting uses training rows and validation-only evaluation. An optional fresh champion initialization replays the existing fixed XGBoost benchmark. Feedback exports are reviewed for future data selection while the pipeline trains on the verified AI4I benchmark. A new labeled dataset needs its own training and evaluation protocol before it can enter the registry gate.

Qualified feedback now has a [separate dataset versioning and training workflow](FEEDBACK_TRAINING.md) with its own holdouts and candidate registry names.

## Review feedback dataset readiness

Export feedback from one source using the [prediction feedback guide](PREDICTION_FEEDBACK.md). Supply its SHA-256 checksum if available.

```bash
python -m src.validate_feedback --feedback feedback/observed.csv --expected-sha256 EXPORT_SHA256
```

The review validates the export schema and row values, unique prediction IDs, UTC timestamps and their order, model lineage, binary outcomes, source consistency, and recorded decision thresholds. It reports class counts, distinct predictors, duplicates, conflicting outcomes for identical readings, and exact overlaps with the original AI4I benchmark.

The default preliminary coverage criteria are 100 distinct predictor rows and at least 10 distinct predictor rows per class. Override them with `--min-rows` and `--min-per-class` to evaluate another review policy. Demo labels, insufficient coverage, conflicting identical predictors, and benchmark overlap produce `review_required`. Passing the preliminary observed-data checks yields `ready_for_review`. That status supports human data review, including representative sampling and a suitable independent evaluation design.

## Train and evaluate a candidate

Use the [locked MLflow environment](EXPERIMENT_TRACKING.md), a committed checkout and the restored benchmark CSV. For a fresh store, add `--initialize-champion` once to create and register the fixed baseline.

```bash
python -m src.data.restore_ai4i
python -m src.retrain_candidate --candidate xgboost --request-id review-001 --initialize-champion
```

The default pipeline evaluates the registered candidate without moving the champion alias. To run a new request with an explicitly requested promotion, pass `--promote`.

```bash
python -m src.retrain_candidate --candidate xgboost --request-id promote-001 --promote
```

Use `--candidate logistic-regression` to reproduce a weaker candidate. Gate rejection produces a JSON report and exit code 1. Invalid inputs or processing failures return an error. The promotion gate reuses the existing Average Precision, detected-failure and false-alarm requirements.

To include a readiness review in the same request, add `--feedback feedback/observed.csv` and optionally `--feedback-sha256 EXPORT_SHA256`. The report includes the feedback review without using its rows in the benchmark fit. A malformed export stops the request. A valid export that still requires review is reported alongside the benchmark result.

Rerun the same request ID with the same configuration to retrieve the recorded result. Incomplete requests reuse finished verified runs and reconcile a promotion that already reached the champion alias. A different candidate, source commit, promotion mode, or feedback digest requires a fresh request ID. The local registry lock serializes retraining and registry changes. The report is saved with the candidate run at `evidence/retraining/<request-id>.json` and can be inspected in the MLflow UI. It includes the recorded champion before and after evaluation, candidate version, and gate evidence.

## GitHub Actions and Codespaces

The **Automated retraining** workflow exercises rejection, evaluation without promotion, retry, feedback readiness, and successful promotion in an isolated registry on pull requests. After the workflow is available on the default branch, select **Run workflow** and choose the model family and optional promotion mode. Download the JSON evidence from the workflow artifact. The runner registry is temporary and its promotion decisions belong to the isolated benchmark execution.

For persistent deployment workflows in Codespaces, use the registry in the existing Compose model volume. Follow the [registry deployment guide](REGISTRY_DEPLOYMENT.md) to select the verified image and matching checkout, then run:

```bash
docker compose run --rm --no-deps -T prepare-model python -m src.retrain_candidate \
  --data /workspace/data/raw/ai4i2020.csv --store /state/mlruns --repository /workspace \
  --request-id compose-retrain-001 --initialize-champion --promote
```

After an eligible promotion, explicitly deploy the champion using `bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --champion --monitoring`. The deployment checks the exact run, version, source revision and promotion evidence before updating the active API model.

See [GitHub Actions manual workflow runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) and the [Model Registry guide](MODEL_REGISTRY.md).
