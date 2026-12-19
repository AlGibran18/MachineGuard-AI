# MachineGuard AI inference API

Phase 7A serves the fitted XGBoost benchmark pipeline from a local MLflow run. Startup checks that the run finished and passed model verification, confirms the manifest and file digests, and checks the model's input schema and frozen threshold. If a check fails, the server stops during startup. A running server loads the fitted pipeline once and needs only the store and model files for prediction.

## Start the server

Use Python 3.12 and install the locked benchmark and MLflow requirements. If you already have a verified run, use its run ID. Otherwise, restore the benchmark CSV and record a run first. [MLflow setup and model verification](EXPERIMENT_TRACKING.md)

```bash
python -m pip install -r requirements.txt -r requirements-mlflow.txt
python -m src.data.restore_ai4i
python -m src.track_experiment
export MACHINEGUARD_MODEL_RUN_ID=RUN_ID
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In PowerShell, set the run ID with `$env:MACHINEGUARD_MODEL_RUN_ID = 'RUN_ID'`, then run the same Uvicorn command. Set `MACHINEGUARD_MLFLOW_STORE` when the SQLite store is outside the default `mlruns/` directory. Change the run by restarting the API with the new run ID.

Open [the interactive OpenAPI docs](http://127.0.0.1:8000/docs), or request `GET /health`. A ready service returns `{"status":"ready","model_run_id":"RUN_ID"}`.

Registry-driven deployments additionally return `model_version` as a string in both `/health` and `/predict`. The service verifies the pinned registry binding and gate evidence when loading the selected model. Use the [registry deployment guide](REGISTRY_DEPLOYMENT.md) to deploy a champion through Compose.

## Predict from one observation

Send a JSON object to `POST /predict` with `Content-Type: application/json`. All six fields are required. The API accepts finite JSON numbers for continuous readings and JSON integers for speed and tool wear. Its numeric upper bounds follow the float32 range for continuous model inputs and the signed int64 range for integers.

| JSON field | Accepted values |
| --- | --- |
| `machine_type` | `L`, `M`, or `H` |
| `air_temperature_k` | Positive air temperature in kelvin |
| `process_temperature_k` | Positive process temperature in kelvin |
| `rotational_speed_rpm` | Positive integer revolutions per minute |
| `torque_nm` | Nonnegative torque in newton-metres |
| `tool_wear_min` | Nonnegative integer minutes of tool wear |

This request uses a validation observation whose score falls exactly on the benchmark alert threshold.

```bash
curl -sS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "machine_type": "M",
    "air_temperature_k": 303.4,
    "process_temperature_k": 311.7,
    "rotational_speed_rpm": 1353,
    "torque_nm": 44.1,
    "tool_wear_min": 192
  }'
```

```json
{
  "failure_probability": 0.2691360414028168,
  "alert": true,
  "decision_threshold": 0.2691360414028168,
  "model_run_id": "RUN_ID",
  "prediction_id": "PREDICTION_ID",
  "predicted_at": "2026-01-01T00:00:00.000000+00:00"
}
```

An alert is raised when the returned probability meets or exceeds the model's threshold. Invalid JSON or readings return HTTP `422` with field-level error details. [Input units and feature definitions](DATA_DICTIONARY.md) · [XGBoost benchmark and interpretation](../reports/XGBOOST_MODEL_CARD.md)

Successful predictions receive a persisted prediction ID. Use `GET /predictions` for paginated history, `POST /predictions/{prediction_id}/feedback` for outcome feedback, and `GET /feedback/quality` for labeled model evaluation. [Feedback API and export guide](PREDICTION_FEEDBACK.md)

## Verification

The local HTTP smoke run replayed all 1,500 AI4I validation observations. Every probability and alert matched the saved pipeline, with a maximum absolute probability difference of 0.0. The service returned 52 alerts, including the example at the exact decision threshold. The automated tests also cover readiness, invalid input, and failed startup for an unverified run or missing or corrupt model files.
