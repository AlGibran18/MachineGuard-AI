# Feedback dataset versioning and candidate training

Feedback candidates use labeled prediction exports from the [feedback loop](PREDICTION_FEEDBACK.md), with an evaluation protocol and MLflow registry names separate from the [AI4I retraining workflow](AUTOMATED_RETRAINING.md).

## Create a dataset snapshot

Use the locked Python 3.12 and MLflow dependencies from [experiment tracking](EXPERIMENT_TRACKING.md). Restore the original AI4I CSV to check for overlap, then export a single feedback source from the local prediction database.

```bash
python -m src.data.restore_ai4i
python -m src.export_feedback --source observed --output feedback/observed.csv
python -m src.version_feedback --feedback feedback/observed.csv --expected-sha256 EXPORT_SHA256
```

Replace `EXPORT_SHA256` with the checksum returned by the export command. The snapshot keeps the exact CSV bytes at `feedback/snapshots/<sha256>/feedback.csv` with a qualification manifest. The SHA-256 identifies the complete export, including prediction identities, timestamps, recorded model lineage, and outcomes. A changed export receives a different version. Existing snapshots are verified and reused. Verify a stored version with:

```bash
python -m src.version_feedback --snapshot-id SNAPSHOT_SHA256
```

Qualification rejects mixed sources, malformed metadata, insufficient distinct rows (100 overall and 10 per class), conflicts for identical predictors, and exact matches with AI4I. Repeated predictors with the same outcome remain in the original snapshot and contribute once to training and evaluation. Snapshot bytes and MLflow storage are local and ignored by Git. Back up the feedback export and manifest together in access-controlled storage. Dataset versioning uses content-addressed local storage alongside the existing DVC pointer for public AI4I.

## Train a feedback candidate

Review the source of observed labels, whether sampling represents deployment conditions, and how outcomes were collected. Record that review and pass its reference explicitly. Train from a clean Git checkout with the locked dependencies.

```bash
python -m src.train_feedback --snapshot-id SNAPSHOT_SHA256 --candidate xgboost --observed-review review-001
```

For a qualified `demo` export, version it in the same way and use `--allow-demo` in place of `--observed-review`. Synthetic feedback exercises the workflow in its own experiment. `--candidate logistic-regression` selects the other supported classifier. The command returns JSON and exits with code 1 for a rejected candidate. Input and operational errors use a separate nonzero exit.

## Evaluation protocol

The fixed `feedback-distinct-stratified-v1` protocol sorts canonical predictor/outcome rows, collapses identical predictors with the same label, and stratifies distinct observations into 70/15/15 training, validation, and test partitions with seed 42. Each partition needs at least two distinct rows per class. Reports record partition sizes and membership SHA-256 hashes. The model sees only six operating readings. Prediction IDs, timestamps, model identity, prior scores, and source remain provenance fields.

Fit preprocessing and the selected classifier on training only. Choose the threshold on validation under a false-positive budget of 10% of validation negatives. Apply that fixed threshold to the untouched test partition. Both validation and test must meet the initial screening criteria.

| Metric | Requirement |
| --- | --- |
| Average Precision | Greater than the cohort's class prevalence (constant-score baseline) |
| Recall | At least 50% |
| False-positive rate | At most 10% |

Test metrics belong to the preselected configuration. Repeatedly selecting models or thresholds using these results consumes the holdout and requires fresh independent evaluation. The current feedback schema has no stable machine identifier, so the split controls exact predictor overlap at observation level. Review temporal dependence and machine-level grouping separately before field deployment. These preliminary metrics and screening criteria do not establish field reliability.

## Inspect MLflow evidence

Tracking records model parameters, dataset checksum, source commit, split policy, validation and test metrics, qualification manifest, and model file hashes. The saved pipeline is downloaded, checked, and reloaded to reproduce scores and alert decisions on both holdouts.

Eligible candidates are registered under `machineguard-feedback-demo-candidate` or `machineguard-feedback-observed-candidate`. Rejected candidates retain evaluation evidence without creating a model version. No serving alias is assigned. The AI4I benchmark promotion and deployment commands continue to use their original registry and evaluation contract. Inspect the evidence in the MLflow UI using the [local tracking guide](EXPERIMENT_TRACKING.md).

Use the [champion-challenger shadow evaluator](SHADOW_EVALUATION.md) with a fresh qualified feedback snapshot to compare a registered candidate against the current AI4I champion on identical observations.

The **Automated retraining** GitHub Actions workflow builds a controlled 160-row demo export using the prediction store, verifies the snapshot, trains an eligible candidate, and checks the benchmark champion and versions. It uploads aggregate JSON evidence. Unit tests also exercise conflicts, overlap, source mismatches, checksum tampering, duplicates, an inadequate model, and source-specific training controls.
