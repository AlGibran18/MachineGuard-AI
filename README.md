<p align="center">
  <img src="docs/images/banner.png" alt="MachineGuard AI: predictive maintenance, from verified data to reversible model releases">
</p>

<p align="center">
  <a href="https://machineguard-algibran.streamlit.app"><img src="https://img.shields.io/badge/live_demo-open-FF4B4B?logo=streamlit&amp;logoColor=white" alt="Open the live demo"></a>
  <a href="https://github.com/AlGibran18/MachineGuard-AI/actions/workflows/tests.yml"><img src="https://github.com/AlGibran18/MachineGuard-AI/actions/workflows/tests.yml/badge.svg?branch=main" alt="Test status"></a>
  <a href="https://github.com/AlGibran18/MachineGuard-AI/releases/latest"><img src="https://img.shields.io/github/v/release/AlGibran18/MachineGuard-AI?color=0F8F84" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/python-3.12-0F8F84" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0F8F84" alt="MIT license"></a>
</p>

**MachineGuard AI** reads six operating conditions of a machine, estimates its failure risk, and shows which readings moved the score. Around that model is a complete MLOps system: verified data, tracked experiments, human-approved releases, gradual traffic, monitoring, and rollback.

**[Open the live demo](https://machineguard-algibran.streamlit.app)** to explore the dashboard and analyze your own readings without an account. The demo sleeps after 12 hours without visitors, so the first page can take a few minutes.

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Design decisions](#design-decisions) · [Limitations](#limitations) · [Documentation](#documentation)

![Tour of the dashboard: the overview, an analysis with its reasons, a ranked CSV file, simulated machines, and model monitoring](docs/images/demo.gif)

## Problem and solution

Failures are rare. In the AI4I 2020 benchmark, only 3.4% of the observations are failures, so a model that never raises an alert would be 96.6% accurate and useless. An alert also needs a reason, and a new model should not replace a working one without evidence.

One request to MachineGuard answers three questions:

| Question | Answer | Method |
| --- | --- | --- |
| Is this condition linked to a failure? | Failure score and alert | XGBoost with a fixed threshold |
| Are these readings unusual? | Independent anomaly score and flag | Isolation Forest |
| Why this score? | Contribution of each reading | Exact TreeSHAP, checked against the served score |

## Results

The test split has 1,500 observations with 51 recorded failures. Each model version was scored on it once, after its features and threshold were fixed.

| Test metric | Version 1.0 | Current model |
| --- | ---: | ---: |
| Average Precision | 0.7510 | **0.8226** |
| Failures detected | 37 of 51 | **44 of 51** |
| False alarms | 14 | **11** |
| Precision | 72.55% | **80.00%** |
| Recall | 72.55% | **86.27%** |

**What changed:** the current model calculates mechanical power, temperature difference, and torque-wear load from the same six readings. The algorithm and its settings stayed the same. The [feature experiment](reports/FEATURE_ENGINEERING.md) shows the comparison.

**Main weakness:** the data is synthetic, and three of its published failure rules use these same quantities. The gain may be smaller on real equipment. The model also misses 7 of the 51 failures, and the test split has now been used twice. The [model card](reports/XGBOOST_MODEL_CARD.md) has the details.

The model was selected on validation, with a budget of at most 20 false alarms for every model:

| Model | Validation Average Precision | Failures detected (of 51) | False alarms |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.3844 | 21 | 20 |
| Decision Tree | 0.4509 | 9 | 3 |
| Random Forest | 0.6796 | 35 | 19 |
| XGBoost, version 1.0 | 0.7602 | 38 | 14 |
| **XGBoost with physical features** | **0.8442** | **45** | **17** |

In the [system audit](reports/SYSTEM_AUDIT.md), all 1,500 served validation results matched the saved model. The `/analyze` request, which returns all three answers, took 28.8 ms at p50 and 40.1 ms at p95 on 4 shared CPUs.

## How it works

```mermaid
flowchart TB
    subgraph build["1. Build and verify"]
        direction LR
        data[("Versioned data<br/>DVC + SHA-256")] --> train["Training<br/>MLflow"] --> gate{"Quality<br/>gate"}
    end
    subgraph release["2. Release step by step"]
        direction LR
        review["Shadow evaluation<br/>+ human approval"] --> canary["Staging, then canary<br/>10% → 25% → 50%"] --> final["Final promotion<br/>or rollback"]
    end
    subgraph serve["3. Serve and observe"]
        direction LR
        ui["Streamlit<br/>dashboard"] --> api["FastAPI<br/>score + reason"] --> monitor["Prometheus<br/>+ Grafana"]
    end
    build --> release --> serve
```

A candidate model must pass every step before it receives all gateway traffic. If a canary model fails, the gateway returns to the current champion and stays there until an operator acts. Outcomes recorded in the dashboard can become the training data of the next candidate. The [architecture guide](docs/ARCHITECTURE.md) shows each service and the release pipeline.

**Built with** Python, scikit-learn, XGBoost, SHAP, MLflow, DVC, FastAPI, Streamlit, Docker Compose, Prometheus, Alertmanager, Grafana, and GitHub Actions.

## Dashboard

The tour above shows the guest demo with simulated machines. The overview puts flagged predictions without a recorded outcome first. Every stored prediction opens with its readings, results, and explanation. The screenshots below show a local demo that replays AI4I rows and runs the sensor simulator.

![Overview page with recent failure scores, the investigation queue, recent predictions, and the deployed model](docs/images/dashboard-overview.png)

**Live Machines** follows virtual machines that wear out, overheat, or run normally. The simulator is off by default, and the dashboard marks its data as simulated.

![Live Machines page with four virtual machines, their failure scores, and recent trends](docs/images/dashboard-machines.png)

<details>
<summary><b>Batch analysis</b>: rank the rows of a CSV file by failure risk</summary>

![Batch Analysis page with results sorted by failure score and the reasons for rejected rows](docs/images/dashboard-batch.png)

A file can have up to 500 rows. A row with a problem is listed with its reason, and the other rows are still analyzed.

</details>

<details>
<summary><b>Model monitoring</b>: input drift, traffic, latency, and service health</summary>

![Model Monitoring page with drift per reading, requests and latency over the last hour, and service health](docs/images/dashboard-monitoring.png)

The demo feedback metrics in this screenshot come from 50 labeled predictions with one failure, so they do not describe model quality.

</details>

## Quick start

You need Git and Docker Engine with Compose v2. No API key or account is required.

```bash
git clone https://github.com/AlGibran18/MachineGuard-AI.git
cd MachineGuard-AI
docker compose build api
docker compose run --rm prepare-model
docker compose --profile monitoring up --wait
```

The preparation step downloads the dataset, checks its SHA-256, trains the benchmark, and verifies the saved model.

| Open | Address |
| --- | --- |
| Dashboard | <http://127.0.0.1:8501> |
| Grafana | <http://127.0.0.1:3000> |
| Prometheus | <http://127.0.0.1:9090> |

In the dashboard, open **Predictive Analysis** and select **Run analysis**. To watch simulated machines on **Live Machines**, start the simulator:

```bash
docker compose --profile simulator up --no-build --no-deps --detach simulator
```

The [demo guide](docs/DEMO.md) has four observations with different outcomes, a setup without Docker, and the cleanup steps.

## Design decisions

| Decision | Reason |
| --- | --- |
| Rank models by Average Precision | Accuracy hides missed failures when only 3.4% of the observations are failures |
| Choose the threshold under a false alarm budget | Every model is compared at the same operating cost, and the test split does not influence the choice |
| Keep the anomaly check separate | It answers another question. Only 2 of its 22 validation flags were recorded failures |
| Withhold an explanation that does not reproduce the score | A plausible but wrong reason is worse than no reason |
| Save preprocessing and model as one artifact | Training and serving cannot apply different transformations |
| Require a recorded human decision for each release step | Good metrics alone do not move traffic to a new model |
| Deploy published images by digest | The image that runs is the image that was tested, scanned, and signed |

## Engineering quality

- **Tests.** Every pull request runs more than 300 Python tests and compares all 1,500 served validation results with the saved model. The batch route must return exactly the same values.
- **Full lifecycle in CI.** The pipeline starts the real containers and runs registry deployment, staging, canary, promotion, rollback, and disaster recovery.
- **Supply chain.** Release images have a vulnerability audit, an SBOM, and signed provenance. A Critical finding with an available fix stops the release.
- **API security.** Keys with three roles, a rate limit, and a body size limit protect all four APIs. CI runs the staging, canary, and promotion test with keys turned on.
- **Alerts.** CI stops the API and checks that the alert fires, reaches its receiver, and resolves.

## Limitations

- **Synthetic data.** AI4I contains single generated observations. The project does not predict when a machine will fail or how long it will last.
- **Simulated machines.** The live view shows generated readings. It is not connected to real sensors.
- **Small test sample.** With 51 failures, one changed detection moves recall by about two percentage points. Failure scores have not been calibrated.
- **No anomaly labels.** An anomaly flag shows distance from the training data and does not confirm a fault.
- **One server, one owner.** The dashboard can run as a [free guest demo](docs/FREE_HOSTING.md) or [on your own server](docs/ONLINE_DEMO.md) with HTTPS, a guest mode, and a login for the owner. There are no other user accounts and no redundancy. Without that setup, published ports bind to the loopback interface.
- **Partial backups.** They do not include feedback snapshots, the canary journal, or host traffic history.
- **Base image findings.** The [system audit](reports/SYSTEM_AUDIT.md) lists 16 High vulnerabilities without a Debian fix.

MachineGuard is a decision-support demo. It does not replace qualified maintenance personnel or safety systems.

## Documentation

| Topic | Guides |
| --- | --- |
| Start here | [Demo](docs/DEMO.md) · [Dashboard](docs/DASHBOARD.md) · [API](docs/INFERENCE_API.md) · [Architecture](docs/ARCHITECTURE.md) · [Development](docs/DEVELOPMENT.md) |
| Model evidence | [Model card](reports/XGBOOST_MODEL_CARD.md) · [Model comparison](reports/XGBOOST_COMPARISON.md) · [Feature experiment](reports/FEATURE_ENGINEERING.md) · [Explanations](reports/XGBOOST_EXPLAINABILITY.md) · [Anomaly detection](reports/ISOLATION_FOREST_VALIDATION.md) · [Drift](reports/DRIFT_MONITORING.md) |
| Data and training | [Dataset](data/README.md) · [Preprocessing](docs/PREPROCESSING.md) · [Tracking](docs/EXPERIMENT_TRACKING.md) · [Retraining](docs/AUTOMATED_RETRAINING.md) · [Feedback](docs/PREDICTION_FEEDBACK.md) · [Feedback training](docs/FEEDBACK_TRAINING.md) |
| Model release | [Registry](docs/MODEL_REGISTRY.md) · [Registry deployment](docs/REGISTRY_DEPLOYMENT.md) · [Shadow evaluation](docs/SHADOW_EVALUATION.md) · [Approval](docs/CONTROLLED_PROMOTION.md) · [Staging](docs/STAGING_DEPLOYMENT.md) · [Canary](docs/CANARY_DEPLOYMENT.md) · [Outcome review](docs/CANARY_OUTCOME_EVALUATION.md) · [Rollout](docs/PROGRESSIVE_CANARY_ROLLOUT.md) · [Final promotion](docs/FINAL_MODEL_PROMOTION.md) |
| Operations | [Operations](docs/OPERATIONS.md) · [Free hosting](docs/FREE_HOSTING.md) · [Own server](docs/ONLINE_DEMO.md) · [Docker Compose](docs/DOCKER_COMPOSE.md) · [Monitoring](docs/MONITORING.md) · [Recovery](docs/RECOVERY.md) |
| Security | [API keys and limits](docs/API_SECURITY.md) · [System audit](reports/SYSTEM_AUDIT.md) · [Image audit](docs/SECURITY_AUDIT.md) · [Published images](docs/GHCR.md) · [Provenance](docs/ARTIFACT_PROVENANCE.md) |
| Project | [Changelog](CHANGELOG.md) · [Roadmap](docs/MLOPS_ROADMAP.md) · [Charter](docs/PROJECT_CHARTER.md) · [Portfolio summary](docs/PORTFOLIO.md) |

## License and attribution

The source code is under the [MIT license](LICENSE). The [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) is distributed under CC BY 4.0. The [dataset guide](data/README.md) documents its source and attribution.

Built by [Al Gibran](https://github.com/AlGibran18).
