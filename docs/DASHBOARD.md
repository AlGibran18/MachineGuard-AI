# MachineGuard AI dashboard

The Streamlit dashboard runs predictions on one AI4I operating observation at a time. The form starts with a validation observation whose score equals the benchmark alert threshold. Streamlit calls FastAPI for readiness and sends the submitted readings to the prediction endpoint. The result includes the score and threshold as percentages along with the alarm decision and model run ID. [FastAPI contract](INFERENCE_API.md)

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

Open [the dashboard](http://127.0.0.1:8501) and click **Run prediction**. For the reference artifact, the sample returns a score and threshold of **26.9136%**, with **Failure alert**. The actual run ID comes from your API response.

The dashboard contacts `http://127.0.0.1:8000` by default. Set `MACHINEGUARD_API_URL` in the Streamlit terminal if FastAPI listens elsewhere. Use a URL that the Streamlit process can reach.

For a registry-backed release, the readiness panel and prediction result display the deployed model version. Refreshing the API status clears a saved prediction when its model run or registry version differs from the current service. [Deploy the registry champion](REGISTRY_DEPLOYMENT.md).

Use **Load or refresh prediction history** to view recent stored predictions, select an unlabeled prediction, and submit its actual condition and feedback source. The quality table groups labeled outcomes by model version and source. [Prediction feedback and quality](PREDICTION_FEEDBACK.md).

## Run in Codespaces

Use the same two-terminal setup inside the codespace. Start FastAPI on port `8000`, then start Streamlit in headless mode on port `8501`.

```bash
python -m streamlit run src/dashboard/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
```

Open port **8501** from the Codespaces **Ports** tab and keep its visibility private. Streamlit reaches the API through the codespace's loopback address, so exposing port `8000` to your browser is optional.

## Recover from errors

- **API unavailable.** Check the FastAPI terminal for startup errors, or confirm the API URL uses the correct host and port. Select **Refresh API status** once the API is running.
- **Readings rejected.** Update the fields listed in the error and submit again.
- **Prediction timed out.** Retry the request after checking API readiness.
