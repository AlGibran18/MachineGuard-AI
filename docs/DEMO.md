# Demo guide

This guide takes a clean checkout to a working dashboard and shows four observations that produce different results. It takes one of two paths. Docker Compose runs the full stack, and the Python path runs only the API and the dashboard.

## Start with Docker Compose

Use Docker Engine with Compose v2, Git, and a connection to the UCI archive and the package registries.

```bash
git clone https://github.com/AlGibran18/MachineGuard-AI.git
cd MachineGuard-AI
docker compose build api
docker compose run --rm prepare-model
docker compose --profile monitoring up --wait
```

The preparation step downloads the dataset, checks its SHA-256, trains the fixed benchmark, verifies the saved model, and prepares the anomaly detector.

| Service | Address |
| --- | --- |
| Dashboard | <http://127.0.0.1:8501> |
| Grafana | <http://127.0.0.1:3000> |
| Prometheus | <http://127.0.0.1:9090> |
| Alertmanager | <http://127.0.0.1:9093> |

## Start with Python

Use Python 3.12 in a virtual environment.

```bash
git clone https://github.com/AlGibran18/MachineGuard-AI.git
cd MachineGuard-AI
python -m pip install -r requirements.txt -r requirements-mlflow.txt -r requirements-dashboard.txt
python -m src.data.restore_ai4i
python -m src.track_experiment
python -m src.prepare_detector
```

`track_experiment` prints a `run_id`. Use it to start the API.

```bash
export MACHINEGUARD_MODEL_RUN_ID=YOUR_RUN_ID
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Start the dashboard in a second terminal with the same environment, then open <http://127.0.0.1:8501>.

```bash
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

## Four observations to try

Open **Predictive Analysis**, enter these readings, and select **Run analysis**. The alert threshold is 16.95% for failure risk and 0.6251 for the anomaly score.

| Input | A. Typical | B. Poor cooling | C. Worn tool | D. Unusual conditions |
| --- | ---: | ---: | ---: | ---: |
| Product type | L | M | L | H |
| Air temperature (K) | 298.1 | 303.4 | 300.0 | 298.5 |
| Process temperature (K) | 308.6 | 311.7 | 310.0 | 309.0 |
| Rotational speed (rpm) | 1551 | 1353 | 1400 | 2800 |
| Torque (Nm) | 42.8 | 44.1 | 58.0 | 5.0 |
| Tool wear (min) | 0 | 192 | 220 | 20 |
| **Expected result** | | | | |
| Failure risk | 0.09% | 59.52% | 93.31% | 72.76% |
| Failure alert | No | Yes | Yes | Yes |
| Anomaly score | 0.4642 | 0.5449 | 0.5052 | 0.6792 |
| Anomaly flag | No | No | No | Yes |
| Largest contribution | Tool wear, lowers risk | Temperature difference, raises risk | Torque-wear load, raises risk | Mechanical power, raises risk |

- **A** shows normal operation. Every large contribution lowers the score.
- **B** is an AI4I validation row. Its air and process temperatures differ by only 8.3 K, which leaves little cooling at a low speed.
- **C** combines high torque with a worn tool. It has a high failure risk without an anomaly flag. The two checks answer different questions.
- **D** exceeds both thresholds. Its speed and torque are far from the reference data, and its mechanical power is low.

The model calculates temperature difference, mechanical power, and torque-wear load from the six readings. The explanation lists them beside the readings.

Observations A, C, and D were chosen for this demo to show different outcomes. They do not measure model quality.

## Analyze a file

1. Open **Batch Analysis** and select **Download sample file**. Its four rows are observations A to D from the table above.
2. Upload the file and select **Analyze file**. The row with the highest failure score comes first, with the reading that had the largest effect.
3. Select **Download results** to keep the table as a CSV file.

The results stay out of the prediction history unless you select **Save the results to the prediction history**.

## Watch simulated machines

The simulator sends readings of four virtual machines every five seconds. It is off by default.

```bash
docker compose --profile simulator up --no-build --no-deps --detach simulator
```

Open **Live Machines**. One cycle takes about four minutes, then each machine starts again as if it had been serviced.

| Machine | What happens in a cycle |
| --- | --- |
| Normal-01, Normal-02 | The failure score stays close to zero |
| Tool-wear-01 | Tool wear rises until the score passes the alert threshold near the end of the cycle |
| Overheating-01 | Cooling fails, then the score raises an alert and the readings become unusual enough for an anomaly flag |

With the Python path, run `python -m src.simulator` in a third terminal instead. [Simulator options](DOCKER_COMPOSE.md#simulate-machines)

Stop the simulator before you compare predictions that you entered yourself, because its readings soon fill the newest 100 predictions on **Overview**.

```bash
docker compose --profile simulator stop simulator
```

## Continue the demo

1. Open **Overview** and check **Investigate first**. Observations B, C, and D appear there, and D comes first because it raised both an alert and an anomaly.
2. Select a row to open its details and record an outcome. Choose **Demo / simulated outcome** as the feedback source.
3. Open the interactive API documentation at <http://127.0.0.1:8000/docs> when you use the Python path. The Compose API is not published on the host.
4. With Compose, open **Model Monitoring** and compare its traffic chart with the **MachineGuard API** dashboard in Grafana.
5. With Compose, stop the API with `docker compose stop api` and watch the availability alert in Alertmanager. Start it again with `docker compose --profile monitoring up --no-build --wait api`. [Alert delivery demo](MONITORING.md#alert-delivery-demo)

The staging, canary, and final promotion lifecycle needs qualified feedback cohorts. `docker/staging_smoke.sh` runs it from start to finish with synthetic feedback in an isolated Compose project. Set `MACHINEGUARD_IMAGE` to a digest-pinned image that matches the checkout first.

## Stop and clean up

```bash
docker compose --profile monitoring --profile simulator down
```

This keeps the model and prediction history for the next start. Add `--volumes` only to delete them permanently.
