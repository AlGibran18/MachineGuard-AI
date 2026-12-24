# MachineGuard AI inference API

The API serves the fitted XGBoost benchmark pipeline from a local MLflow run. Startup checks that the run finished and passed model verification, confirms the manifest and file digests, and checks the model's input schema and frozen threshold. If a check fails, the server stops during startup. A running server loads the fitted pipeline once and needs only the store and model files for prediction.

## Start the server

Use Python 3.12 and install the locked benchmark and MLflow requirements. If you already have a verified run, use its run ID. Otherwise, restore the benchmark CSV and record a run first. [MLflow setup and model verification](EXPERIMENT_TRACKING.md)

```bash
python -m pip install -r requirements.txt -r requirements-mlflow.txt
python -m src.data.restore_ai4i
python -m src.track_experiment
python -m src.prepare_detector
export MACHINEGUARD_MODEL_RUN_ID=RUN_ID
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In PowerShell, set the run ID with `$env:MACHINEGUARD_MODEL_RUN_ID = 'RUN_ID'`, then run the same Uvicorn command. Set `MACHINEGUARD_MLFLOW_STORE` when the SQLite store is outside the default `mlruns/` directory. Change the run by restarting the API with the new run ID.

Open [the interactive OpenAPI docs](http://127.0.0.1:8000/docs), or request `GET /health`. A ready service returns `{"status":"ready","model_run_id":"RUN_ID"}`.

Registry-driven deployments additionally return `model_version` as a string in both `/health` and `/predict`. The service verifies the pinned registry binding and gate evidence when loading the selected model. Use the [registry deployment guide](REGISTRY_DEPLOYMENT.md) to deploy a champion through Compose.

## Keys and limits

Every client can send 600 requests per minute with bodies of up to 16 KB. A batch can use 256 KB and counts as 10 requests. The API answers `429` or `413` above these limits. If API keys are turned on, send one in the `X-API-Key` header. Predictions and feedback need an `operator` key. [API security](API_SECURITY.md)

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

This request uses an AI4I validation observation.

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
  "failure_probability": 0.5952144265174866,
  "alert": true,
  "decision_threshold": 0.16947101056575775,
  "model_run_id": "RUN_ID",
  "prediction_id": "PREDICTION_ID",
  "predicted_at": "2026-01-01T00:00:00.000000+00:00"
}
```

An alert is raised when the returned probability meets or exceeds the model's threshold. Invalid JSON or readings return HTTP `422` with field-level error details. [Input units and feature definitions](DATA_DICTIONARY.md) · [XGBoost benchmark and interpretation](../reports/XGBOOST_MODEL_CARD.md)

Successful predictions receive a persisted prediction ID. Use `GET /predictions` for filtered and paginated history, `GET /predictions/{prediction_id}` for one prediction with its explanation, `POST /predictions/{prediction_id}/feedback` for outcome feedback, and `GET /feedback/quality` for labeled model evaluation. [Feedback API and export guide](PREDICTION_FEEDBACK.md)

`GET /deployment` describes the loaded model, its benchmark metrics, the anomaly detector, and the release. It also reads the registered versions and the champion alias from the MLflow store on each request, because the champion can change while the API runs. If the registry cannot be read, `registry` is null and `registry_error` gives the reason. The other fields remain available.

`GET /registry/versions/{version}` returns the run, benchmark metrics, and latest gate evidence of one registered version. The evidence must name the same version, run, and file, otherwise it is withheld and `evidence_error` gives the reason. `GET /promotions` returns the approved and production versions, promotion ID, reviewed traffic stages, and decisions for each feedback source. Both routes are read-only. They omit the names and notes of reviewers because API keys are optional.

## Analyze an observation

`/explain`, `/detect-anomaly`, and `/analyze` accept the same six fields and validation rules as `/predict`.

| Endpoint | Returns | Saved in prediction history |
| --- | --- | --- |
| `POST /explain` | Prediction fields and `explanation` | No |
| `POST /detect-anomaly` | Anomaly score, threshold, flag, and detector identity | No |
| `POST /analyze` | `prediction`, `explanation`, and `anomaly` | Yes, once per request |

```bash
curl -sS http://127.0.0.1:8000/analyze \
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

This is the reference response with identifiers replaced and the last seven contributions omitted.

```json
{
  "prediction": {
    "failure_probability": 0.5952144265174866,
    "alert": true,
    "decision_threshold": 0.16947101056575775,
    "model_run_id": "RUN_ID",
    "prediction_id": "PREDICTION_ID",
    "predicted_at": "2026-01-01T00:00:00.000000+00:00"
  },
  "explanation": {
    "method": "exact_tree_shap",
    "model_family": "xgboost",
    "base_margin": -3.40352463722229,
    "raw_margin": 0.3855641186237335,
    "contributions": [
      {"feature": "temperature_difference_k", "value": 8.3, "contribution": 2.878847360610962},
      {"feature": "rotational_speed_rpm", "value": 1353, "contribution": 2.2374203205108643}
    ],
    "encoded_contributions": {
      "Type_H": 0.0024584054481238127,
      "Type_L": -0.08254675567150116,
      "Type_M": -0.09521043300628662,
      "Air temperature [K]": 0.18945854902267456,
      "Process temperature [K]": -0.002307317452505231,
      "Rotational speed [rpm]": 2.2374203205108643,
      "Torque [Nm]": -0.6967115998268127,
      "Tool wear [min]": -0.27672702074050903,
      "Mechanical power [W]": -0.34869328141212463,
      "Temperature difference [K]": 2.878847360610962,
      "Torque-wear load [min Nm]": -0.016899097710847855
    }
  },
  "anomaly": {
    "anomaly_score": 0.5448724126877701,
    "is_anomaly": false,
    "anomaly_threshold": 0.6250994933966336,
    "detector_model": "machineguard-ai4i-anomaly",
    "detector_version": "1",
    "detector_run_id": "DETECTOR_RUN_ID",
    "reference_dataset_sha256": "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
  }
}
```

### Label the source

`/analyze` accepts three optional query parameters. `save=false` returns the result without storing it, and the response then has no `prediction_id`. The other two label the stored prediction. None of them reaches the model.

| Parameter | Values |
| --- | --- |
| `source` | `api` (default), `manual`, `csv`, or `simulator` |
| `machine_id` | Up to 40 letters, numbers, spaces, dots, hyphens, or underscores, starting with a letter or number |

The label comes from the client, so use it to sort predictions and not as proof of their origin. `GET /machines` returns the newest prediction and recent scores of each simulated machine.

### Read the explanation

Contributions are in log-odds. `base_margin` plus all contributions equals `raw_margin`, and the logistic function converts `raw_margin` to `failure_probability`. A positive value raises the model output for this observation. It does not identify the physical cause of a failure.

`contributions` lists the six inputs and the three features that the current XGBoost model calculates from them, from the largest to the smallest absolute effect. The calculated features are `mechanical_power_w`, `temperature_difference_k`, and `torque_wear_load_min_nm`. A version 1.0 or Logistic Regression model returns only the six inputs. The machine type value is the sum of its three one-hot columns, which appear separately in `encoded_contributions`.

| `method` | Model | Calculation |
| --- | --- | --- |
| `exact_tree_shap` | XGBoost | Exact TreeSHAP on the fitted feature matrix |
| `linear_log_odds` | Logistic Regression | Coefficient times transformed value, with the intercept as the base |

The two methods use different baselines, so compare contribution sizes only within one model.

Every explanation is checked against its margin and the served score. If a check fails, `/explain` returns `503`. `/analyze` still returns the prediction, omits `explanation`, and sets `explanation_error`.

### Read the anomaly result

The anomaly score measures how unusual the readings are relative to AI4I training rows without recorded failures. It is not a failure probability, and it can disagree with the failure alert. [Threshold and validation overlap](../reports/ISOLATION_FOREST_VALIDATION.md)

## Analyze many observations

`POST /analyze/batch` accepts 1 to 500 observations. Each one has the six readings and an optional `machine_id`.

```bash
curl -sS http://127.0.0.1:8000/analyze/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "observations": [
      {"machine_id": "Press-02", "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
       "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192}
    ],
    "save": false
  }'
```

`items` keeps the order of the request. Each item has the failure score, alert, anomaly score, anomaly flag, and `leading`, the contribution with the largest absolute value. Use `GET /predictions/{prediction_id}` for all contributions of a saved row.

- One invalid observation rejects the whole request with HTTP `422`. The dashboard checks a file row by row before it sends a request.
- `save` stores all rows with the source `csv`, or none if the database write fails. The default is `false`.
- A missing detector or an unverified explanation leaves its fields null. The failure scores remain available.
- Only the benchmark API on port `8000` offers this route. Staging, production, and the canary gateway do not.

On 4 shared CPUs, a batch of 500 rows took a median of 34 ms. One `/analyze` request took 34 ms at p50 in the same run, so a batch avoids almost all of the cost per request. The [serving audit](../reports/SYSTEM_AUDIT.md) compares every batch value with the single responses.

## Read the drift report

`GET /drift` compares the newest 500 predictions of the loaded model with the 7,000 AI4I training rows. It returns `insufficient_data` until the model has 100 stored predictions. `simulated_predictions` counts those that come from the simulator.

| Field | Meaning |
| --- | --- |
| `metric` | Total variation for the machine type, and the first Wasserstein distance in the unit of the input for the other values |
| `distance` | Distance between the stored predictions and the training rows |
| `sampling_limit` | The 95th percentile of the same distance for 200 random training samples with the same number of rows |
| `exceeds_limit` | Whether the distance is larger than the sampling limit |

The report also compares the failure scores. The limits describe sampling variation and are not alert thresholds. Seven values are checked, so one can exceed its limit by chance. A drift result says nothing about model quality without recorded outcomes.

The training inputs are stored as `drift/training_reference.json` on the anomaly detector run with a SHA-256 tag. `python -m src.prepare_detector` adds them to a detector from an earlier version when the benchmark CSV is available. Without a verified reference, `GET /drift` returns `503` and the other routes keep working. The separate [batch drift report](../reports/DRIFT_MONITORING.md) measures a simulated torque offset.

## Anomaly detector artifact

`python -m src.prepare_detector` fits the detector on the verified AI4I training split. It continues only when the threshold and the 22 validation flags match the published benchmark. The command saves the pipeline, threshold, validation scores, source commit, and library versions in an MLflow run, reloads the stored copy, and compares all 1,500 validation scores. It then registers the version as `machineguard-ai4i-anomaly` and moves the `reference` alias. Later calls reuse the detector while it passes verification.

The detector is saved with Skops. Loading it requires trusting scikit-learn's internal tree type, which Skops flags because a crafted file could crash the process. MachineGuard therefore checks the manifest and file digests against MLflow before it opens the file. These checks detect changed files. They do not protect against someone who can rewrite both the MLflow database and the artifacts.

Docker Compose prepares the detector with the model. If it is missing, changed, or saved with different library versions, the API logs the reason and continues to serve predictions. `/detect-anomaly` returns `503`, and `/analyze` omits `anomaly` and sets `anomaly_error`. Run the preparation again and restart the API to restore it.

## Analysis through staging and the canary gateway

| Service | `/explain` | `/analyze` | Anomaly result |
| --- | --- | --- | --- |
| Benchmark API, port 8000 | Yes | Yes | Included |
| Staging and production APIs | Yes | Yes | Not included |
| Canary gateway, port 8002 | No | Yes | Requested from the benchmark API |

The gateway may serve two consecutive requests with different models. It therefore offers only `/analyze`, where the prediction and explanation come from one backend response. Routing, identity checks, fallback, and the outcome journal work as they do for `/predict`. A rejected explanation or an unavailable detector does not change routing. [Canary deployment](CANARY_DEPLOYMENT.md#analyze-traffic)

## Verification

The local HTTP smoke run replayed all 1,500 AI4I validation observations. Every probability and alert matched the saved pipeline, with a maximum absolute probability difference of 0.0. The service returned 62 alerts, including one observation whose score equals the decision threshold. The automated tests also cover readiness, invalid input, and failed startup for an unverified run or missing or corrupt model files.

The same 1,500 observations were replayed through `/analyze` with eight parallel clients for both supported model families. Results were compared with the saved classifier and an independently fitted detector.

| Check | XGBoost | Logistic Regression |
| --- | ---: | ---: |
| Maximum score difference | 0.0 | 3.6e-16 |
| Maximum margin reconstruction error | 3.7e-06 | 1.8e-15 |
| Maximum score error from the explained margin | 6.9e-08 | 5.6e-17 |
| Maximum anomaly score difference | 0.0 | 0.0 |
| Anomaly flags | 22 | 22 |
