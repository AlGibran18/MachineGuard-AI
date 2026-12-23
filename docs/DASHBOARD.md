# MachineGuard AI dashboard

The Streamlit dashboard analyzes one AI4I operating observation at a time. Streamlit checks FastAPI readiness and sends the submitted readings to `POST /analyze`. The failure prediction, explanation, and anomaly result come from that one response, and the dashboard does not recalculate them. [FastAPI contract](INFERENCE_API.md#analyze-an-observation)

![Dashboard analysis of the sample observation](images/dashboard.png)

## Read the analysis

| Section | What it shows |
| --- | --- |
| Failure risk | Failure score, alert threshold, and decision. A score at or above the threshold raises an alert. |
| Anomaly check | How unusual the readings are relative to AI4I training rows without recorded failures. The score is not a failure probability and can disagree with the failure alert. |
| What moved the failure score | The contribution of each reading in log-odds, from the largest to the smallest effect. Red bars raise the score and blue bars lower it. |
| Contribution values | The same values as a table, with the calculation method, base value, and model output. |
| Model details | Model run ID, registry version, prediction ID, and detector identity from the response. |

Contributions describe the model output. They do not identify the physical cause of a failure.

The dashboard connects to the benchmark API on port `8000`. Requests through the canary gateway on port `8002` have their own history and feedback. [Canary deployment](CANARY_DEPLOYMENT.md#analyze-traffic)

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

Open [the dashboard](http://127.0.0.1:8501) and click **Analyze readings**. The form starts with a validation observation whose score equals the benchmark alert threshold. For the reference artifacts, the sample returns a score and threshold of **26.9136%** with **Failure alert**, and an anomaly score of **0.5449** against a threshold of **0.6251** with **Within the reference range**. The actual run ID comes from your API response.

The dashboard contacts `http://127.0.0.1:8000` by default. Set `MACHINEGUARD_API_URL` in the Streamlit terminal if FastAPI listens elsewhere. Use a URL that the Streamlit process can reach.

For a registry-backed release, the readiness panel and prediction result display the deployed model version. Refreshing the API status clears a saved analysis when its model run or registry version differs from the current service. [Deploy the registry champion](REGISTRY_DEPLOYMENT.md).

Open the **History and feedback** tab and select **Load or refresh prediction history** to view recent stored predictions, select an unlabeled prediction, and submit its actual condition and feedback source. The quality table groups labeled outcomes by model version and source. [Prediction feedback and quality](PREDICTION_FEEDBACK.md).

## Run in Codespaces

Use the same two-terminal setup inside the codespace. Start FastAPI on port `8000`, then start Streamlit in headless mode on port `8501`.

```bash
python -m streamlit run src/dashboard/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
```

Open port **8501** from the Codespaces **Ports** tab and keep its visibility private. Streamlit reaches the API through the codespace's loopback address, so exposing port `8000` to your browser is optional.

## Recover from errors

- **API unavailable.** Check the FastAPI terminal for startup errors, or confirm the API URL uses the correct host and port. Select **Refresh API status** once the API is running.
- **Anomaly result unavailable.** The failure prediction still works. Prepare the detector and restart the API. [Detector artifact](INFERENCE_API.md#anomaly-detector-artifact)
- **Explanation unavailable.** The API withheld an explanation that did not reproduce the score. The prediction remains valid.
- **Readings rejected.** Update the fields listed in the error and submit again.
- **Request timed out.** Retry the request after checking API readiness.
