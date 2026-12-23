# MachineGuard AI dashboard

The Streamlit dashboard covers failure prediction, anomaly detection, stored predictions, API monitoring, and the model registry. Every value comes from the running services. The dashboard does not score observations or read the model store itself.

![Predictive Analysis page for an observation with a failure alert](images/dashboard.png)

## Pages

| Page | What it shows | Source |
| --- | --- | --- |
| Overview | Counts of recent alerts, anomalies, and recorded outcomes, a chart of recent failure scores, and the deployed model | `GET /predictions`, `GET /feedback/quality`, `GET /deployment` |
| Predictive Analysis | Failure score, anomaly score, and feature contributions for one set of readings | `POST /analyze` |
| Prediction History | Stored predictions with readings and anomaly results, and the form for recording an outcome | `GET /predictions`, `POST /predictions/{prediction_id}/feedback` |
| Model Monitoring | Requests, rejections, server errors, and mean response time since the API started, with quality from recorded outcomes | `GET /metrics`, `GET /feedback/quality` |
| Model Registry | Registered versions, current champion, benchmark results, and the state of each serving stage | `GET /deployment` and the `GET /health` route of each stage |

![Overview page with recent failure scores and deployment details](images/dashboard-overview.png)

The alert and anomaly counts on **Overview** cover the last 100 predictions. A prediction made through `POST /predict`, or stored before version 1.0.0, has no anomaly result and appears as **Not checked**.

## Read the analysis

The failure prediction, explanation, and anomaly result come from one `POST /analyze` response. [FastAPI contract](INFERENCE_API.md#analyze-an-observation)

| Section | What it shows |
| --- | --- |
| Failure score | Failure score, alert threshold, and decision. A score at or above the threshold raises an alert. |
| Anomaly score | How unusual the readings are relative to AI4I training rows without recorded failures. The score is not a failure probability and can disagree with the failure alert. |
| Model explanation | The contribution of each reading in log-odds, from the largest to the smallest effect. Red bars raise the score and teal bars lower it. |
| Contribution values | The same values as a table, with the calculation method, base value, and model output. |
| Model details | Model run ID, registry version, prediction ID, and detector identity from the response. |

Contributions describe the model output. They do not identify the physical cause of a failure.

The dashboard connects to the benchmark API on port `8000`. Requests through the canary gateway on port `8002` have their own history and feedback. [Canary deployment](CANARY_DEPLOYMENT.md#analyze-traffic)

## Read the deployment status

**Model Registry** compares the version loaded by the API with the current champion alias. They differ after a promotion until the new champion is deployed.

The **Deployment status** table checks four serving stages. The benchmark API is always required. Staging, the canary gateway, and production run only while their Compose profile is active, so **Not running** is their normal state in the standard demo. **Fallback** means the canary gateway returned all traffic to the champion. Outside Docker Compose, set `MACHINEGUARD_STAGING_URL`, `MACHINEGUARD_CANARY_URL`, or `MACHINEGUARD_PRODUCTION_URL` in the Streamlit terminal to check a stage. Without a URL, the stage shows **Not configured**.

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

Open [the dashboard](http://127.0.0.1:8501), select **Predictive Analysis**, and click **Run analysis**. The form starts with a validation observation whose score equals the benchmark alert threshold. For the reference artifacts, the sample returns a score and threshold of **26.91%** with **Failure alert**, and an anomaly score of **0.5449** against a threshold of **0.6251** with **Within the reference range**. The actual run ID comes from your API response.

The dashboard contacts `http://127.0.0.1:8000` by default. Set `MACHINEGUARD_API_URL` in the Streamlit terminal if FastAPI listens elsewhere. Use a URL that the Streamlit process can reach.

For a registry-backed release, the sidebar and prediction result display the deployed model version. **Refresh** clears a saved analysis when its model run or registry version differs from the current service. [Deploy the registry champion](REGISTRY_DEPLOYMENT.md).

Open **Prediction History** to browse stored predictions, choose one without an outcome, and record its actual condition and feedback source. **Model Monitoring** groups the recorded outcomes by model version and source. [Prediction feedback and quality](PREDICTION_FEEDBACK.md)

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
- **Readings rejected.** Update the fields listed in the error and submit again.
- **Registry unavailable.** Predictions still work because the model is already loaded. Check that the API can read its MLflow store, then select **Refresh**.
- **Request timed out.** Retry the request after checking API readiness.
