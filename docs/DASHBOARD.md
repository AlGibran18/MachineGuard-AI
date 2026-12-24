# MachineGuard AI dashboard

The Streamlit dashboard covers failure prediction, anomaly detection, stored predictions, model monitoring, and the model registry. Every value comes from the running services. The dashboard does not score observations or read the model store itself, and it cannot promote or roll back a model.

![Predictive Analysis page for an observation with a failure alert](images/dashboard.png)

## Pages

| Page | What it shows | Source |
| --- | --- | --- |
| Overview | Recent failure scores, counts, and the flagged predictions to investigate first | `GET /predictions`, `GET /deployment` |
| Predictive Analysis | Failure score, anomaly score, and feature contributions for one set of readings | `POST /analyze` |
| Batch Analysis | Failure score, anomaly result, and largest effect for each row of a CSV file | `POST /analyze/batch` |
| Live Machines | Latest score and recent trend of each simulated machine | `GET /machines` |
| Prediction History | Stored predictions with filters, details, and the outcome form | `GET /predictions`, `GET /predictions/{prediction_id}`, `POST /predictions/{prediction_id}/feedback` |
| Model Monitoring | Model performance, data drift, traffic, latency, and service health | `GET /deployment`, `GET /feedback/quality`, `GET /drift`, `GET /metrics`, Prometheus |
| Model Registry | Serving and champion versions, serving stages, gate evidence, and promotion state | `GET /deployment`, `GET /registry/versions/{version}`, `GET /promotions`, the `GET /health` route of each stage |

![Overview page with recent failure scores and the investigation list](images/dashboard-overview.png)

Red marks a failure alert, amber marks an anomaly or a value that needs review, and teal or green marks a normal result.

A private dashboard has no login, and everyone who opens it can store data. On a [public dashboard](ONLINE_DEMO.md), guests can use every page without storing anything, and only the owner can save results and record outcomes.

## Find what needs attention

Every count on **Overview** describes the same scope, the newest 100 predictions. **Investigate first** lists the predictions in that scope that raised an alert or an anomaly and have no recorded outcome. Predictions with both flags come first, followed by alerts and then anomalies. Each group is sorted by failure score. The order is a reading aid and not a new model score.

Select a point in the chart or a row in a table to open the prediction details. They contain the readings, both scores with their thresholds, the model and detector versions, the explanation, and the outcome. The API recomputes the explanation only when the loaded model made the prediction and reproduces its stored score. Otherwise, the details state why the explanation is unavailable.

**Prediction History** filters by outcome, decision, anomaly result, UTC date, source, and exact machine name. **Needs an outcome** lists every prediction without feedback. A prediction made through `POST /predict`, or stored before version 1.0.0, has no anomaly result and appears as **Not checked**.

## Read the analysis

The failure prediction, explanation, and anomaly result come from one `POST /analyze` response. The dashboard rejects a response whose explanation describes other readings. [FastAPI contract](INFERENCE_API.md#analyze-an-observation)

| Section | What it shows |
| --- | --- |
| Failure score | Failure score, alert threshold, and decision. A score at or above the threshold raises an alert. |
| Anomaly score | How unusual the readings are relative to AI4I training rows without recorded failures. The score is not a failure probability and can disagree with the failure alert. |
| Model explanation | The analyzed readings, the three largest effects, and the contribution of each reading in log-odds. Red bars raise the score and teal bars lower it. |
| Contribution values | The same values as a table, with the calculation method, base value, and model output. |
| Model details | Model run ID, registry version, prediction ID, and detector identity from the response. |

Contributions describe the model output. They do not identify the physical cause of a failure. If you change the form after an analysis, a notice states that the results belong to the previous readings.

The dashboard connects to the benchmark API on port `8000`. Requests through the canary gateway on port `8002` have their own history and feedback. [Canary deployment](CANARY_DEPLOYMENT.md#analyze-traffic)

## Analyze a CSV file

![Batch Analysis page with results sorted by failure score and the reasons for rejected rows](images/dashboard-batch.png)

**Batch Analysis** reads a UTF-8 CSV file with up to 500 rows and 1 MB. The six reading columns use the names of the API fields or the original AI4I column names. An optional `machine_id` column names the machine. Other columns are listed and ignored. A file from a spreadsheet with a decimal comma works when semicolons separate its columns.

| Situation | Result |
| --- | --- |
| A row has a missing or invalid value | The row is listed with its number and reason. The other rows are analyzed. |
| A reading column is missing, or the file is not a CSV | The whole file is rejected with the reason |
| The file has more than 500 rows | The file is rejected. Split it into smaller files. |

Row numbers match the row numbers of a spreadsheet. **Largest effect** names the contribution with the largest absolute value, which can also lower the score. Every value equals the result of a single analysis of the same readings.

**Download results** writes the table with the alert threshold and the model identity. Machine names must start with a letter or number, so no exported cell can start a spreadsheet formula.

Results are not stored by default, because a large file would replace the predictions in the drift report. Select **Save the results to the prediction history** to store them with the source **CSV file**.

## Watch the simulated machines

![Live Machines page with four virtual machines, their failure scores, and recent trends](images/dashboard-machines.png)

**Live Machines** refreshes every five seconds and shows up to 24 simulated machines with their newest 60 scores. A machine without a reading in the last minute is marked **No new readings** and leaves the counts. [Start the simulator](DOCKER_COMPOSE.md#simulate-machines)

The simulated readings are ordinary predictions of the served model. They also appear in **Overview**, **Prediction History**, and the drift report. A notice states how many of the shown predictions are simulated. The simulator records no outcomes, and the API accepts only a demo outcome for its predictions.

## Read the monitoring page

![Model Monitoring page with performance, drift, traffic, and latency](images/dashboard-monitoring.png)

| Section | How to read it |
| --- | --- |
| Server error rate and p95 latency | Values since the API started. The p95 is estimated from the histogram buckets of `GET /metrics`, in the same way as Prometheus. |
| Feedback coverage | Share of all stored predictions with a recorded outcome. |
| Model performance | Benchmark results of the served model beside the quality from its recorded outcomes. The two describe different data, so compare them with care. |
| Data drift | Distance between recent predictions of the served model and the AI4I training rows. It needs at least 100 predictions. [Drift report](INFERENCE_API.md#read-the-drift-report) |
| Requests and latency over time | The last hour from Prometheus. Start Docker Compose with the `monitoring` profile to record it. |
| Service health | The API, detector, serving stages, and Prometheus with its firing alerts. |

A drift limit is the distance that 95% of random training samples of the same size stay below. A value above it shows that the inputs differ from the training data. It does not show that the model became worse, and readings entered by hand usually exceed it.

## Read the deployment status

**Serving version** is the model loaded by the API. **Champion version** is the version approved in the registry. A promotion changes only the champion, so the two differ until the new champion is deployed, and the page explains the difference when it occurs. [Deploy the registry champion](REGISTRY_DEPLOYMENT.md)

The **Deployment status** table checks four serving stages. The benchmark API is always required. Staging, the canary gateway, and production run only while their Compose profile is active, so **Not running** is their normal state in the standard demo. **Fallback** means the canary gateway returned all traffic to the champion, and the table names the recorded reason. A running stage also lists its approval run, deployment, and promotion IDs.

**Feedback model promotion** reads the approved and production versions with the final promotion journal of each feedback source. **Needs review** means the journal and the registry alias disagree. Promotion and rollback stay in the reviewed command-line steps. [Final model promotion](FINAL_MODEL_PROMOTION.md)

**Model run and evidence** shows the benchmark metrics, the latest gate decision, and the full identifiers of one registered version.

Outside Docker Compose, set `MACHINEGUARD_STAGING_URL`, `MACHINEGUARD_CANARY_URL`, `MACHINEGUARD_PRODUCTION_URL`, or `MACHINEGUARD_PROMETHEUS_URL` in the Streamlit terminal to connect a service. A stage without a URL shows **Not configured**.

## Run locally

Install the three locked requirements in a Python 3.12 environment from the repository root.

```bash
python -m pip install -r requirements.txt -r requirements-mlflow.txt -r requirements-dashboard.txt
```

In the first terminal, start FastAPI with a finished and verified MLflow run. The API guide explains how to create one and how to set the run ID in PowerShell. [Start the API](INFERENCE_API.md#start-the-server)

In a second terminal with the same Python environment, start the dashboard.

```bash
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the dashboard](http://127.0.0.1:8501), select **Predictive Analysis**, and click **Run analysis**. The form starts with an AI4I validation observation. For the reference artifacts, the sample returns a score of **59.52%** against a threshold of **16.95%** with **Failure alert**, and an anomaly score of **0.5449** against a threshold of **0.6251** with **Within the reference range**. The actual run ID comes from your API response.

The dashboard contacts `http://127.0.0.1:8000` by default. Set `MACHINEGUARD_API_URL` in the Streamlit terminal if FastAPI listens elsewhere. Use a URL that the Streamlit process can reach.

For a registry-backed release, the sidebar and prediction result display the deployed model version. **Refresh** clears a saved analysis when its model run or registry version differs from the current service. [Deploy the registry champion](REGISTRY_DEPLOYMENT.md).

Open **Prediction History**, choose **Needs an outcome**, and select a row to record the actual condition and feedback source. [Prediction feedback and quality](PREDICTION_FEEDBACK.md)

## Run in Codespaces

Use the same two-terminal setup inside the codespace. Start FastAPI on port `8000`, then start Streamlit in headless mode on port `8501`.

```bash
python -m streamlit run src/dashboard/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
```

Open port **8501** from the Codespaces **Ports** tab and keep its visibility private. Streamlit reaches the API through the codespace's loopback address, so exposing port `8000` to your browser is optional.

## Recover from errors

- **API unavailable.** Check the FastAPI terminal for startup errors, or confirm the API URL uses the correct host and port. Select **Refresh** once the API is running.
- **Anomaly result unavailable.** The failure prediction still works. Prepare the detector and restart the API. [Detector artifact](INFERENCE_API.md#anomaly-detector-artifact)
- **Explanation unavailable.** The API withheld an explanation that did not reproduce the score. The prediction remains valid.
- **Drift unavailable.** The detector run has no drift reference. Run `python -m src.prepare_detector` with the benchmark CSV and restart the API. In Docker Compose, run `docker compose run --rm prepare-model` and recreate the API.
- **Readings rejected.** Update the fields listed in the error and submit again.
- **Registry unavailable.** Predictions still work because the model is already loaded. Check that the API can read its MLflow store, then select **Refresh**.
- **Request timed out.** Retry the request after checking API readiness.
