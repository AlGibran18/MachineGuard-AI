# Prediction history and outcome feedback

MachineGuard records each successful prediction in a SQLite database. The record contains the server-generated prediction ID and UTC timestamp, the six AI4I input readings, the failure probability, alert threshold and decision, MLflow run ID, and deployed registry version when available. It also contains the source (`manual`, `csv`, `simulator`, or `api`) and an optional machine name. Predictions stored before these columns existed show **Not recorded**. Prediction responses return the unique ID so an outcome can be linked to the exact prediction. Invalid requests and failed inference produce no prediction record. The server returns an error if it cannot persist a successful prediction.

The local database defaults to `mlruns/predictions.sqlite3` (or `predictions.sqlite3` inside a configured MLflow store). Set `MACHINEGUARD_PREDICTION_DB` to use another local path. Compose uses `/state/predictions.sqlite3` in the existing persistent model volume. Predictions and feedback survive service recreation, model deployment changes, and backup recovery.

## Record an outcome in the dashboard

Start the [dashboard](DASHBOARD.md) or [Compose services](DOCKER_COMPOSE.md) and submit the readings. Open **Prediction History** and choose **Needs an outcome** to list the predictions without feedback. Select a row to open its readings, results, explanation, and model identity. Record the actual machine condition (failure or no failure) and its source in the same window.

- **Demo / simulated outcome** records a synthetic or manually assigned demonstration label.
- **Observed outcome** records an outcome supplied from an actual labeled observation.

Use demo labels for the AI4I portfolio demo. Feedback is reported by source, so simulated labels and observed outcomes remain distinct. Save feedback once the condition is known. Repeating the same outcome and source is idempotent; attempting to replace an existing outcome returns a conflict. The feedback timestamp records when the label was entered.

## API contract

Every successful `POST /predict` includes `prediction_id` and `predicted_at` alongside its usual response fields. List history and record feedback using the API.

```bash
curl -sS 'http://127.0.0.1:8000/predictions?limit=20&offset=0'
curl -sS -X POST 'http://127.0.0.1:8000/predictions/PREDICTION_ID/feedback' \
  -H 'Content-Type: application/json' \
  -d '{"actual_failure":1,"feedback_source":"demo"}'
curl -sS 'http://127.0.0.1:8000/feedback/quality'
```

The history endpoint accepts page sizes from 1 to 100 and nonnegative offsets. These optional filters can be combined.

| Parameter | Values |
| --- | --- |
| `alert` | `true` or `false` |
| `anomaly` | `flagged`, `in_range`, or `not_checked` |
| `outcome` | `missing`, `recorded`, `failure`, or `no_failure` |
| `date_from`, `date_to` | Inclusive UTC dates such as `2026-01-31` |
| `source` | `manual`, `csv`, `simulator`, or `api` |
| `machine_id` | Exact machine name |

`GET /predictions/{prediction_id}` returns one record with its explanation. The explanation is recomputed only when the loaded model made the prediction and reproduces the stored score. Otherwise, `explanation` is null and `explanation_error` gives the reason.

A feedback request requires a binary integer outcome and a source of `demo` or `observed`. Unknown IDs return HTTP 404, conflicting outcomes and `observed` outcomes for simulated readings return HTTP 409, and invalid request data returns HTTP 422.

## Model quality from feedback

The quality response counts total, labeled, and unlabeled predictions; it groups labeled records by model run, registry version, threshold, and label source. For a group with both actual classes, it recalculates Average Precision, ROC AUC, precision, recall, F1 and the confusion counts using the originally recorded threshold. For a group with one class, it returns its confusion counts with `insufficient_classes` status and unavailable ranking and rate metrics. The dashboard displays class coverage, AP, precision, recall, and false alarms for each group.

Feedback metrics reflect only the labeled predictions received by the service and can be affected by selective labeling and small samples. Use representative labeled observations for production quality assessment. The fixed benchmark evaluation retains its existing split protocol.

## Export feedback for candidate training

Choose a source to export. The CLI writes a new CSV with the six canonical AI4I features, the `Machine failure` outcome, prediction and feedback timestamps, model lineage, and score/threshold metadata. It prints the row count and SHA-256 checksum; only labeled rows of the requested source are exported.

```bash
python -m src.export_feedback --source demo --output feedback/demo.csv
```

For Docker Compose, execute the exporter inside the API container and copy the file into a local directory.

```bash
mkdir -p feedback
docker compose exec -T api python -m src.export_feedback \
  --database /state/predictions.sqlite3 --source demo --output /tmp/machineguard-feedback.csv
docker compose cp api:/tmp/machineguard-feedback.csv feedback/demo.csv
```

Choose a fresh output path for each export. Use `--source observed` for separately recorded outcomes. The exported rows preserve the model and label provenance needed for later data review and retraining. Keep the application and feedback exports within the private demo environment; the project uses private Codespaces port forwarding.

Review an export using `python -m src.validate_feedback --feedback feedback/observed.csv`. The [automated retraining guide](AUTOMATED_RETRAINING.md) explains the readiness checks and current benchmark training scope.

The [backup and recovery workflow](RECOVERY.md) includes a consistent SQLite snapshot of prediction history when it exists. CI tests logging, idempotent feedback, conflicting labels, quality results, source-specific CSV export, service recreation, registry deployment changes, rollback, and backup recovery.
