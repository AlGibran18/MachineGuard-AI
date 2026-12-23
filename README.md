# MachineGuard AI

**AI-powered predictive maintenance and MLOps platform**

[![Tests](https://github.com/AlGibran18/MachineGuard-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/AlGibran18/MachineGuard-AI/actions/workflows/tests.yml)

MachineGuard AI estimates whether a machine operating condition is associated with a recorded failure, checks how unusual the readings are, and explains each score. It also covers the path from a verified dataset to monitored and reversible model releases.

![MachineGuard dashboard with a failure alert, anomaly score, and feature contributions](docs/images/dashboard.png)

The project uses the synthetic **AI4I 2020 Predictive Maintenance Dataset**. Its results describe this benchmark and do not establish performance on real equipment.

[Results](#results) · [Quick start](#quick-start) · [Demo guide](docs/DEMO.md) · [Architecture](docs/ARCHITECTURE.md) · [API](docs/INFERENCE_API.md) · [Operations](docs/OPERATIONS.md) · [Model card](reports/XGBOOST_MODEL_CARD.md) · [Limitations](#limitations) · [Changelog](CHANGELOG.md)

## Highlights

- **Three answers from one request.** Failure risk, an independent anomaly check, and an explanation that must reproduce the served score.
- **Verified artifacts.** Preprocessing and model are saved together. Every load checks file digests, and the release tests compare all 1,500 validation results with the saved model.
- **Controlled releases.** Candidates pass a quality gate, shadow evaluation, human approval, staging, and canary traffic before final promotion. Each step can be rolled back.
- **Traceable images.** CI scans each image, records its components, and signs the published digest.

## Results

XGBoost was selected on the validation split with a budget of at most 20 false alarms.

| Model | Mean training CV AP | Validation AP | Detected failures (of 51) | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4790 | 0.3844 | 21 | 20 |
| Decision Tree | 0.4065 | 0.4509 | 9 | 3 |
| Random Forest | 0.7182 | 0.6796 | 35 | 19 |
| XGBoost | **0.7450** | **0.7602** | **38** | **14** |

| Final check | Result |
| --- | --- |
| Test split at the frozen threshold | 0.7510 Average Precision, 37 of 51 failures detected, 14 false alarms |
| Anomaly detector on validation | 22 of 1,500 observations flagged, 2 of them recorded failures |
| Served results compared with saved artifacts | 1,500 of 1,500 match |
| Simulated +10 Nm torque drift | Validation alerts rise from 52 to 182 |
| `/predict` latency on 4 shared CPUs | p50 8.1 ms, p95 10.4 ms |
| `/analyze` latency on 4 shared CPUs | p50 29.5 ms, p95 42.0 ms |

Details: [tree comparison](reports/TREE_MODEL_COMPARISON.md) · [XGBoost comparison](reports/XGBOOST_COMPARISON.md) · [model card](reports/XGBOOST_MODEL_CARD.md) · [anomaly detection](reports/ISOLATION_FOREST_VALIDATION.md) · [explanations](reports/XGBOOST_EXPLAINABILITY.md) · [drift](reports/DRIFT_MONITORING.md) · [system audit](reports/SYSTEM_AUDIT.md)

## Quick start

Use Docker Engine with Compose v2. Run the commands from the repository root.

```bash
docker compose build api
docker compose run --rm prepare-model
docker compose up --wait
```

Open the dashboard at <http://127.0.0.1:8501>, open **Predictive Analysis**, and select **Run analysis**. The preparation step downloads and verifies the dataset, trains the fixed benchmark, and stores the verified model in a named volume.

To include Prometheus, Alertmanager, and Grafana, start the stack with `docker compose --profile monitoring up --wait`. The [demo guide](docs/DEMO.md) also covers setup without Docker and four observations with different outcomes. For ports, stopping, and troubleshooting, see the [Compose guide](docs/DOCKER_COMPOSE.md).

## Getting started

Use Python 3.12 to reproduce the benchmark. The dev container installs the locked benchmark dependencies.

```bash
python -m pip install -r requirements.txt
python -m src.data.restore_ai4i
python -m pytest -q
python -m src.compare_boosting
```

The restore command checks the benchmark SHA-256 and writes `data/raw/ai4i2020.csv`. Tests for optional components are skipped until you install `requirements-mlflow.txt` and `requirements-dashboard.txt`.

| Task | Command or notebook | Result |
| --- | --- | --- |
| Validate and explore AI4I | [Data understanding](notebooks/01_data_understanding.ipynb), [EDA](notebooks/02_exploratory_analysis.ipynb) | Schema, quality checks, and feature distributions |
| Verify the feature pipeline | [Preprocessing guide](docs/PREPROCESSING.md) | Feature roles, split counts, and reproducible transforms |
| Train the baseline | `python -m src.train_baseline` | [Dummy and Logistic Regression results](reports/LOGISTIC_REGRESSION_BASELINE.md) |
| Compare alert thresholds | `python -m src.analyze_thresholds` | [Precision–recall and alert counts](reports/LOGISTIC_REGRESSION_THRESHOLDS.md) |
| Compare class weights | `python -m src.compare_class_weights` | [Unweighted and balanced results](reports/LOGISTIC_REGRESSION_CLASS_WEIGHTS.md) |
| Compare tree models | `python -m src.compare_tree_models` | [Decision Tree and Random Forest results](reports/TREE_MODEL_COMPARISON.md) |
| Compare boosting | `python -m src.compare_boosting` | [XGBoost and Random Forest results](reports/XGBOOST_COMPARISON.md) |
| Reproduce final scoring | `python -m src.evaluate_final` | [Fixed-threshold test results and model card](reports/XGBOOST_MODEL_CARD.md) |
| Record the fixed benchmark in MLflow | `python -m src.track_experiment` | [SQLite run, metrics, and verified model artifact](docs/EXPERIMENT_TRACKING.md) |
| Verify a saved MLflow run | `python -m src.verify_model_artifact --run-id RUN_ID` | [Validation score and alert parity](docs/EXPERIMENT_TRACKING.md#verify-a-saved-model) |
| Compare anomaly and failure alerts | `python -m src.evaluate_anomalies` | [Isolation Forest threshold and validation alert overlap](reports/ISOLATION_FOREST_VALIDATION.md) |
| Explain a verified XGBoost run | `python -m src.explain_predictions --run-id RUN_ID` | [TreeSHAP feature ranking, example predictions, and additivity checks](reports/XGBOOST_EXPLAINABILITY.md) |
| Prepare the anomaly detector for serving | `python -m src.prepare_detector` | [Verified detector artifact and `reference` alias](docs/INFERENCE_API.md#anomaly-detector-artifact) |
| Measure batch drift for a verified XGBoost run | `python -m src.monitor_drift --run-id RUN_ID` | [Feature and score distances, alert counts, and distribution plots](reports/DRIFT_MONITORING.md) |
| Serve a verified XGBoost run | `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000` | [FastAPI setup and prediction contract](docs/INFERENCE_API.md) |
| Open the analysis dashboard | `python -m streamlit run src/dashboard/app.py` | [Local and Codespaces dashboard setup](docs/DASHBOARD.md) |

The experiment commands print JSON and accept `--data` for another path to an AI4I CSV. Update direct dependencies in `requirements.in` and regenerate the lock with `uv pip compile --universal --python-version 3.12 requirements.in --output-file requirements.txt`.

## API

| Endpoint | Result |
| --- | --- |
| `GET /health` | Readiness and model identity |
| `POST /predict` | Failure score, alert, threshold, and model identity |
| `POST /explain` | The same score with verified contributions from the serving model |
| `POST /detect-anomaly` | Isolation Forest score, threshold, flag, and detector identity |
| `POST /analyze` | Prediction, explanation, and anomaly result in one response |
| `GET /predictions` | Prediction history with filters for alert, anomaly, outcome, and date |
| `GET /predictions/{prediction_id}` | One prediction with its readings, results, explanation, and outcome |
| `POST /predictions/{prediction_id}/feedback` | Recorded outcome for one prediction |
| `GET /feedback/quality` | Model quality from labeled predictions |
| `GET /drift` | Distance between recent predictions and the training data |
| `GET /deployment` | Served model, anomaly detector, registry versions, and champion |
| `GET /registry/versions/{version}` | Run, benchmark metrics, and gate evidence of one version |
| `GET /promotions` | Approved and production versions with their promotion decisions |

XGBoost explanations use exact TreeSHAP, and Logistic Regression explanations use coefficient contributions to the log-odds. The API withholds an explanation that does not reproduce the served score. [Request examples](docs/INFERENCE_API.md) · [Dashboard guide](docs/DASHBOARD.md)

## Model lifecycle

```mermaid
flowchart LR
    Data["Versioned data"] --> Train["Training and<br/>quality gate"]
    Train --> Review["Shadow evaluation<br/>and human approval"]
    Review --> Canary["Staging and<br/>canary 10%, 25%, 50%"]
    Canary --> Final["Final promotion<br/>or rollback"]
    Final -->|"feedback"| Data
```

| Stage | What it does | Guide |
| --- | --- | --- |
| Dataset versioning | Restore the exact CSV from a DVC pointer and SHA-256 | [Dataset guide](data/README.md#dvc-versioning) |
| Experiment tracking | Record data, code, metrics, and a verified model artifact in MLflow | [Tracking](docs/EXPERIMENT_TRACKING.md) |
| Model registry | Compare a candidate with the champion on ranking, detections, and false alarms | [Registry](docs/MODEL_REGISTRY.md) · [Deployment](docs/REGISTRY_DEPLOYMENT.md) |
| Prediction feedback | Store predictions and outcomes, report quality, and export labeled data | [Feedback](docs/PREDICTION_FEEDBACK.md) |
| Retraining | Train a candidate from the benchmark or a versioned feedback snapshot | [Retraining](docs/AUTOMATED_RETRAINING.md) · [Feedback training](docs/FEEDBACK_TRAINING.md) |
| Shadow evaluation | Replay independent feedback through the champion and the candidate | [Shadow evaluation](docs/SHADOW_EVALUATION.md) |
| Approval and staging | Require a recorded human decision, then deploy the exact approved model | [Approval](docs/CONTROLLED_PROMOTION.md) · [Staging](docs/STAGING_DEPLOYMENT.md) |
| Canary | Split traffic, fall back to the champion on failure, and review outcomes at each stage | [Canary](docs/CANARY_DEPLOYMENT.md) · [Outcome review](docs/CANARY_OUTCOME_EVALUATION.md) · [Rollout](docs/PROGRESSIVE_CANARY_ROLLOUT.md) |
| Final promotion | Route all gateway traffic to the reviewed model, with rollback | [Final promotion](docs/FINAL_MODEL_PROMOTION.md) |

## Operations

The [operations guide](docs/OPERATIONS.md) lists the commands for deployment, status, rollback, backup, and common problems.

| Area | What is included | Guide |
| --- | --- | --- |
| Monitoring | API metrics, Grafana dashboard, and tested alerts | [Monitoring](docs/MONITORING.md) |
| Published images | Digest-pinned start, upgrade, and rollback | [Container registry](docs/GHCR.md) |
| Security | Vulnerability audit, SBOM, and restricted containers | [Security audit](docs/SECURITY_AUDIT.md) |
| Provenance | Signed build and SBOM attestations | [Verification](docs/ARTIFACT_PROVENANCE.md) |
| Recovery | Checksummed backup and restore | [Recovery](docs/RECOVERY.md) |

Pull requests run the Python tests, the image audit, and the complete Compose lifecycle, including staging, canary, rollback, and recovery.

## Limitations

- AI4I is synthetic and contains single observations. The project does not estimate Remaining Useful Life or predict when a machine will fail.
- The test split has 51 failures, so one changed detection moves recall by about two percentage points. Failure scores have not been calibrated.
- Anomaly flags have no ground-truth labels. They show distance from the training reference and do not confirm a fault.
- The API has no authentication, rate limit, or request size limit. Published ports bind to the loopback interface.
- Backups do not include feedback snapshots, the canary journal, or host traffic history.
- The base image has 16 High vulnerabilities without a Debian fix at the time of the [system audit](reports/SYSTEM_AUDIT.md).

MachineGuard is a decision-support demo. It does not replace qualified maintenance personnel or safety systems.

## Repository structure

The source modules are organized by responsibility.

```text
MachineGuard-AI/
├── .devcontainer/               # Python 3.12 development environment
├── .dockerignore                # Allowlist for the image build context
├── .dvc/                        # DVC workspace and cache configuration
├── .github/workflows/tests.yml    # Tests, image audit, publication, and attestations
├── .github/workflows/retraining.yml # Retraining, feedback, shadow evaluation, and approval checks
├── .streamlit/config.toml         # Dashboard theme and server address
├── Dockerfile                    # Image shared by model preparation, API, and dashboard
├── compose.yaml                  # Benchmark, staging, and optional canary services
├── data/
│   ├── raw/                      # Original CSV, kept locally
│   │   └── ai4i2020.csv.dvc        # DVC pointer for the benchmark CSV
│   ├── processed/                # Storage reserved for generated data
│   └── README.md                  # Download, provenance, and attribution
├── docs/
│   ├── DEMO.md                    # Guided demo from a clean checkout
│   ├── OPERATIONS.md              # Deployment, rollback, backup, and troubleshooting
│   ├── PORTFOLIO.md               # Project summary for a CV, LinkedIn, and interviews
│   ├── ARCHITECTURE.md            # Pipeline, runtime, and release diagrams
│   ├── ARTIFACT_PROVENANCE.md     # Signed provenance and SBOM verification
│   ├── AUTOMATED_RETRAINING.md    # Repeatable candidate training and feedback review
│   ├── DATA_DICTIONARY.md         # Feature roles, target, and units
│   ├── DASHBOARD.md               # Local and Codespaces dashboard setup
│   ├── DOCKER_COMPOSE.md           # Container setup and integration checks
│   ├── EXPERIMENT_TRACKING.md      # Local MLflow setup and model verification
│   ├── FEEDBACK_TRAINING.md        # Feedback snapshots and candidate evaluation
│   ├── CONTROLLED_PROMOTION.md    # Human approval and staging governance
│   ├── STAGING_DEPLOYMENT.md      # Pinned approved model staging and rollback
│   ├── CANARY_DEPLOYMENT.md       # Traffic splitting, fallback, and monitoring
│   ├── CANARY_OUTCOME_EVALUATION.md # Outcome journal and rollout review gate
│   ├── PROGRESSIVE_CANARY_ROLLOUT.md # Evidence-bound traffic promotion and rollback
│   ├── FINAL_MODEL_PROMOTION.md   # Source-scoped full deployment and final rollback
│   ├── SHADOW_EVALUATION.md         # Independent champion-challenger replay
│   ├── images/                    # Dashboard screenshots
│   ├── GHCR.md                    # Image publication and digest-pinned runs
│   ├── INFERENCE_API.md            # Local FastAPI setup and request contract
│   ├── MLOPS_ROADMAP.md           # Milestones and acceptance criteria
│   ├── MODEL_REGISTRY.md         # Model versions, promotion gate, and rollback
│   ├── MONITORING.md              # Prometheus setup, queries, and demo traffic
│   ├── PREPROCESSING.md           # Split, transforms, and evaluation protocol
│   ├── PREDICTION_FEEDBACK.md      # Prediction history, feedback, and quality metrics
│   ├── RECOVERY.md                # Backup and disaster recovery
│   ├── REGISTRY_DEPLOYMENT.md     # Registry-driven deployment and recovery
│   ├── SECURITY_AUDIT.md          # Image vulnerabilities, SBOM, and release gate
│   └── PROJECT_CHARTER.md         # Scope, goals, and risks
├── docker/
│   ├── check_alert_delivery.py   # Verify the webhook receives firing and recovery events
│   ├── check_operational_alert.py # Verify Prometheus alert state transitions
│   ├── analysis_smoke.py          # Verify anomaly, explanation, and analysis responses
│   ├── feedback_smoke.py          # Verify feedback and quality after service transitions
│   ├── monitoring_smoke.py       # Verify demo traffic in Prometheus
│   ├── prepare_model.py          # Verify and select the Compose model run
│   ├── model_state.py            # Export and restore the model volume
│   ├── recovery.py               # Package and verify release backups
│   ├── registry_smoke.sh          # Verify registry deployments and recovery
│   ├── release_smoke.sh          # Verify upgrade, rollback, and disaster recovery
│   ├── run_demo.py               # Verify and record release changes
│   ├── run_staging.py            # Verify and record staging release changes
│   ├── run_canary.py             # Start, advance, finalize or roll back verified gateway traffic
│   ├── canary_rollout.py         # Durable traffic-change action journal
│   ├── canary_smoke.py            # Verify canary routing and Prometheus scrapes
│   ├── canary_outcome_smoke.py    # Verify independent demo outcome feedback
│   ├── staging_smoke.sh          # End-to-end approved staging lifecycle
│   ├── run_demo.sh               # Start a published image by digest
│   ├── security_audit.py         # Audit the local release image and generate its SBOM
│   ├── smoke.py                  # Compare dashboard output with the live API
│   ├── smoke.sh                  # Verify startup and volume persistence
│   └── verify_attestations.py    # Verify signed GHCR image provenance and SBOM
├── monitoring/
│   ├── prometheus.yml             # Internal FastAPI scrape target
│   ├── alertmanager/              # Notification routing and local demo webhook
│   ├── grafana/                   # Provisioned Prometheus source and API dashboard
│   ├── rules/                     # Prometheus operational alerts
│   └── tests/                     # Prometheus rule fixtures
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_exploratory_analysis.ipynb
├── reports/
│   ├── DRIFT_MONITORING.md
│   ├── ISOLATION_FOREST_VALIDATION.md
│   ├── LOGISTIC_REGRESSION_BASELINE.md
│   ├── LOGISTIC_REGRESSION_THRESHOLDS.md
│   ├── LOGISTIC_REGRESSION_CLASS_WEIGHTS.md
│   ├── SYSTEM_AUDIT.md            # Security review, serving parity, and performance
│   ├── TREE_MODEL_COMPARISON.md
│   ├── XGBOOST_COMPARISON.md
│   ├── XGBOOST_EXPLAINABILITY.md
│   ├── XGBOOST_MODEL_CARD.md
│   ├── drift_distributions.png
│   ├── logistic_thresholds.png
│   ├── shap_examples.png
│   └── shap_importance.png
├── src/
│   ├── anomaly/
│   │   ├── artifacts.py           # Detector bundle, registry alias, and verification
│   │   └── isolation_forest.py    # Detector and training reference threshold
│   ├── api/
│   │   ├── analysis.py            # Anomaly and explanation responses
│   │   ├── app.py                 # FastAPI model startup and inference endpoints
│   │   ├── staging.py             # Isolated approved feedback model API
│   │   ├── production.py          # Internal final promoted feedback model API
│   │   ├── deployment.py          # Served model, gate evidence, and promotion state
│   │   ├── canary.py              # Approval-aware routing and fallback gateway
│   │   ├── metrics.py             # Request, latency, and alert metrics
│   │   └── schemas.py             # Typed request and response schemas
│   ├── dashboard/
│   │   ├── app.py                 # Navigation, API status, and page startup
│   │   ├── client.py              # Service requests and error handling
│   │   ├── components.py          # Shared cards, prediction details, and summary tables
│   │   ├── explanation.py         # Contribution chart and table
│   │   ├── theme.py               # Logo and card styles
│   │   ├── trends.py              # Failure score, drift, traffic, and latency charts
│   │   └── views/                 # Overview, analysis, history, monitoring, and registry pages
│   ├── data/
│   │   ├── ai4i.py                # Benchmark source, path, and SHA-256
│   │   ├── feedback_snapshots.py  # Content-addressed feedback versions
│   │   ├── restore_ai4i.py        # Verified UCI archive restoration
│   │   └── validation.py          # AI4I schema and integrity checks
│   ├── features/
│   │   ├── schema.py              # Shared feature and target names
│   │   └── preprocessing.py      # Splits and fitted transformations
│   ├── models/
│   │   ├── artifacts.py           # MLflow model bundle and parity checks
│   │   ├── feedback_artifacts.py  # Verify feedback candidate identity and evidence
│   │   ├── shadow_evidence.py      # Reproduce shadow evidence for review
│   │   ├── deployment.py         # Pin the registry version and gate evidence
│   │   ├── boosting.py            # Fixed CPU XGBoost pipeline
│   │   ├── evaluation.py          # Cross-validation, thresholds, and metrics
│   │   ├── explainability.py       # TreeSHAP and linear contributions
│   │   ├── forest.py              # Random Forest reference pipeline
│   │   ├── margins.py             # Margin and score reconstruction checks
│   │   └── logistic.py            # Reference model pipeline
│   ├── monitoring/
│   │   ├── drift.py               # Paired torque simulation and distribution metrics
│   │   ├── feedback.py            # Prediction history, labels, and quality aggregation
│   │   ├── live_drift.py          # Compare stored predictions with the training inputs
│   │   └── canary_feedback.py     # Persistent canary rollout and outcome journal
│   ├── dataset.py                 # Compatibility import for data validation
│   ├── preprocessing.py           # Compatibility import for the feature pipeline
│   ├── model_comparison.py        # Compatibility import for shared evaluation
│   ├── analyze_thresholds.py      # CLI for threshold analysis
│   ├── audit_serving.py           # CLI for serving parity and API performance
│   ├── approve_feedback.py       # CLI for approval, staging verification, and rollback
│   ├── compare_boosting.py        # CLI for the boosting comparison
│   ├── compare_class_weights.py   # CLI for the class-weight comparison
│   ├── compare_tree_models.py     # CLI for the tree comparison
│   ├── evaluate_anomalies.py      # CLI for validation alert overlap
│   ├── evaluate_final.py          # CLI for fixed-threshold test scoring
│   ├── evaluate_shadow.py         # CLI for independent champion-challenger evaluation
│   ├── evaluate_canary.py         # CLI for outcome quality and rollout decisions
│   ├── verify_canary_rollout.py   # Replay approved rollout evidence before advancing traffic
│   ├── final_promotion.py         # Source-specific registry promotion and rollback
│   ├── export_feedback.py         # CLI for source-specific labeled feedback exports
│   ├── explain_predictions.py     # CLI for global and individual explanations
│   ├── monitor_drift.py           # CLI for the reproducible batch drift report
│   ├── prepare_detector.py        # CLI for the served anomaly detector artifact
│   ├── retrain_candidate.py       # CLI for verified candidate retraining and evaluation
│   ├── model_registry.py         # CLI for the MLflow registry and promotion gate
│   ├── source_revision.py         # Source commit and working tree state without git
│   ├── staging_deployment.py     # Verify, pin, and probe approved staging candidates
│   ├── track_experiment.py        # CLI for local MLflow tracking and model export
│   ├── train_baseline.py          # CLI for training the baseline
│   ├── train_feedback.py          # CLI for training and evaluating feedback candidates
│   ├── validate_feedback.py       # CLI for feedback export readiness checks
│   ├── version_feedback.py        # CLI for creating and verifying feedback snapshots
│   └── verify_model_artifact.py   # CLI for reloading a model and checking predictions
├── tests/                         # Data, preprocessing, and evaluation tests
├── requirements.in                # Direct dependencies
├── requirements.txt               # Resolved dependency lock
├── requirements-dvc.in             # Optional DVC dependency
├── requirements-dvc.txt            # Resolved DVC dependency lock
├── requirements-dashboard.in      # Optional Streamlit dependency
├── requirements-dashboard.txt     # Resolved dashboard dependency lock
├── requirements-mlflow.in          # Optional tracking dependency
├── requirements-mlflow.txt         # Resolved tracking dependency lock
├── CHANGELOG.md                   # Release history
├── LICENSE
└── README.md
```

The existing imports from `src.dataset`, `src.preprocessing`, and `src.model_comparison` remain available.

## Project history

The [MLOps roadmap](docs/MLOPS_ROADMAP.md) records each milestone with its acceptance criteria and lists possible extensions after version 1.0. The [portfolio summary](docs/PORTFOLIO.md) describes the project for a CV or interview.

## Dataset and license

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) is distributed under CC BY 4.0. The source code is under [MIT](LICENSE). Dataset handling and attribution are documented in the [dataset guide](data/README.md).
