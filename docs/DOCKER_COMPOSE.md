# Run MachineGuard AI with Docker Compose

The demo runs FastAPI and Streamlit from one Python 3.12 image. FastAPI reads the selected, verified XGBoost run from a named volume. Streamlit talks to `http://api:8000` on the Compose network and publishes its own port on host loopback.

## Prepare and start

Use a Docker engine with Compose v2. Run these commands from a regular Git checkout of the repository root.

```bash
docker info
docker compose build api
docker compose run --rm prepare-model
docker compose up --wait
```

The preparation command uses the original AI4I CSV from `data/raw/ai4i2020.csv` when present. Otherwise, it downloads the UCI archive. It checks the dataset SHA-256, trains the fixed XGBoost benchmark, and selects the run only after MLflow prediction verification succeeds. It also prepares the [anomaly detector](INFERENCE_API.md#anomaly-detector-artifact), or reuses the verified one in the volume. A detector failure is reported and leaves the classifier deployment available. The checkout is mounted read-only during preparation. The API keeps the model and tracking database in the `model-state` volume, with the same `/state/mlruns` path in both containers. [Dataset handling](../data/README.md)

Open [the dashboard on port 8501](http://127.0.0.1:8501), select **Predictive Analysis**, and click **Run analysis**. The page shows the failure score, anomaly score, feature contributions, and model identity. Set `MACHINEGUARD_DASHBOARD_PORT` before startup to use another host port.

In a Codespace where `docker info` succeeds, open the dashboard port from the **Ports** tab with private visibility. The project also documents running FastAPI and Streamlit directly in the Codespace Python environment. [Codespaces dashboard guide](DASHBOARD.md#run-in-codespaces)

## Stop and resume

```bash
docker compose down
docker compose up --wait
```

The volume retains the database, Skops bundle, and run selection when the containers are removed. Keep the same Compose project name to reuse it. To select a newly prepared model in the manual workflow, run `docker compose run --rm prepare-model` again and recreate the API with `docker compose up --no-build --force-recreate --wait api`. Wait until the API is healthy before requesting a prediction.

## Verify and troubleshoot

```bash
docker compose ps
docker compose logs api dashboard
bash docker/smoke.sh
```

The smoke test builds the image in a separate Compose project, verifies dashboard readiness, and compares the Streamlit result with the live FastAPI response. It then recreates the services and checks for the same score, decision, threshold, model run ID, explanation, and anomaly result. It removes its own test volume when finished.

If the API reports a missing run, rerun model preparation and confirm the selected run message. If the dashboard port is busy, set `MACHINEGUARD_DASHBOARD_PORT` to a free port and recreate the services.

Set `MACHINEGUARD_IMAGE` to use a pulled registry image with this Compose configuration. [Run a published image](GHCR.md#run-a-published-image)
