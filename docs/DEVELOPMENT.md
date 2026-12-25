# MachineGuard AI development guide

This guide covers the Python setup, the command for each experiment, and the location of every module. To run the complete application, use the [demo guide](DEMO.md).

## Set up the environment

Use Python 3.12 to reproduce the benchmark. The dev container installs the locked benchmark dependencies.

```bash
python -m pip install -r requirements.txt
python -m src.data.restore_ai4i
python -m pytest -q
python -m src.compare_boosting
```

The restore command checks the benchmark SHA-256 and writes `data/raw/ai4i2020.csv`. Tests for optional components are skipped until you install `requirements-mlflow.txt` and `requirements-dashboard.txt`.

## Commands and notebooks

| Task | Command or notebook | Result |
| --- | --- | --- |
| Validate and explore AI4I | [Data understanding](../notebooks/01_data_understanding.ipynb), [EDA](../notebooks/02_exploratory_analysis.ipynb) | Schema, quality checks, and feature distributions |
| Verify the feature pipeline | [Preprocessing guide](PREPROCESSING.md) | Feature roles, split counts, and reproducible transforms |
| Train the baseline | `python -m src.train_baseline` | [Dummy and Logistic Regression results](../reports/LOGISTIC_REGRESSION_BASELINE.md) |
| Compare alert thresholds | `python -m src.analyze_thresholds` | [Precision–recall and alert counts](../reports/LOGISTIC_REGRESSION_THRESHOLDS.md) |
| Compare class weights | `python -m src.compare_class_weights` | [Unweighted and balanced results](../reports/LOGISTIC_REGRESSION_CLASS_WEIGHTS.md) |
| Compare tree models | `python -m src.compare_tree_models` | [Decision Tree and Random Forest results](../reports/TREE_MODEL_COMPARISON.md) |
| Compare boosting | `python -m src.compare_boosting` | [XGBoost and Random Forest results](../reports/XGBOOST_COMPARISON.md) |
| Compare physical features | `python -m src.compare_features` | [Feature experiment on training folds and validation](../reports/FEATURE_ENGINEERING.md) |
| Reproduce final scoring | `python -m src.evaluate_final` | [Fixed-threshold test results and model card](../reports/XGBOOST_MODEL_CARD.md) |
| Record the fixed benchmark in MLflow | `python -m src.track_experiment` | [SQLite run, metrics, and verified model artifact](EXPERIMENT_TRACKING.md) |
| Verify a saved MLflow run | `python -m src.verify_model_artifact --run-id RUN_ID` | [Validation score and alert parity](EXPERIMENT_TRACKING.md#verify-a-saved-model) |
| Compare anomaly and failure alerts | `python -m src.evaluate_anomalies` | [Isolation Forest threshold and validation alert overlap](../reports/ISOLATION_FOREST_VALIDATION.md) |
| Explain a verified XGBoost run | `python -m src.explain_predictions --run-id RUN_ID` | [TreeSHAP feature ranking, example predictions, and additivity checks](../reports/XGBOOST_EXPLAINABILITY.md) |
| Prepare the anomaly detector for serving | `python -m src.prepare_detector` | [Verified detector artifact and `reference` alias](INFERENCE_API.md#anomaly-detector-artifact) |
| Measure batch drift for a verified XGBoost run | `python -m src.monitor_drift --run-id RUN_ID` | [Feature and score distances, alert counts, and distribution plots](../reports/DRIFT_MONITORING.md) |
| Serve a verified XGBoost run | `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000` | [FastAPI setup and prediction contract](INFERENCE_API.md) |
| Open the analysis dashboard | `python -m streamlit run src/dashboard/app.py` | [Local and Codespaces dashboard setup](DASHBOARD.md) |

The experiment commands print JSON and accept `--data` for another path to an AI4I CSV. Update direct dependencies in `requirements.in` and regenerate the lock with `uv pip compile --universal --python-version 3.12 requirements.in --output-file requirements.txt`.

## Record the dashboard tour

The GIF in the README is a recording of the guest demo. Node.js, Playwright with Chromium, and FFmpeg are needed only for this step. Start the demo in an environment with the packages of `src/dashboard/requirements.txt`:

```bash
python -m streamlit run src/dashboard/streamlit_app.py
```

Open the dashboard once and wait about six minutes, so the simulator can store enough readings for alerts and the drift comparison. Then record the tour:

```bash
node docs/record_demo.js http://127.0.0.1:8501 docs/images/demo
```

The script also writes `docs/images/demo.mp4`, which Git ignores. It cuts out page loading and draws the pointer and the captions.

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
│   ├── API_SECURITY.md            # API keys, roles, limits, and rotation
│   ├── ARTIFACT_PROVENANCE.md     # Signed provenance and SBOM verification
│   ├── AUTOMATED_RETRAINING.md    # Repeatable candidate training and feedback review
│   ├── DATA_DICTIONARY.md         # Feature roles, target, and units
│   ├── DASHBOARD.md               # Local and Codespaces dashboard setup
│   ├── DEVELOPMENT.md             # Setup, commands, and repository structure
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
│   ├── record_demo.js             # Records the tour of the dashboard
│   ├── images/                    # README banner, dashboard screenshots, and recorded tour
│   ├── GHCR.md                    # Image publication and digest-pinned runs
│   ├── INFERENCE_API.md            # Local FastAPI setup and request contract
│   ├── MLOPS_ROADMAP.md           # Milestones and acceptance criteria
│   ├── MODEL_REGISTRY.md         # Model versions, promotion gate, and rollback
│   ├── MONITORING.md              # Prometheus setup, queries, and demo traffic
│   ├── PREPROCESSING.md           # Split, transforms, and evaluation protocol
│   ├── PREDICTION_FEEDBACK.md      # Prediction history, feedback, and quality metrics
│   ├── FREE_HOSTING.md            # Guest demo on Streamlit Community Cloud
│   ├── ONLINE_DEMO.md             # Public dashboard with HTTPS and an owner login
│   ├── RECOVERY.md                # Backup and disaster recovery
│   ├── REGISTRY_DEPLOYMENT.md     # Registry-driven deployment and recovery
│   ├── SECURITY_AUDIT.md          # Image vulnerabilities, SBOM, and release gate
│   └── PROJECT_CHARTER.md         # Scope, goals, and risks
├── docker/
│   ├── check_alert_delivery.py   # Verify the webhook receives firing and recovery events
│   ├── check_operational_alert.py # Verify Prometheus alert state transitions
│   ├── analysis_smoke.py          # Verify anomaly, explanation, and analysis responses
│   ├── access_smoke.py            # Verify blocked requests against the running API
│   ├── access_smoke.sh            # Verify startup, limits, and rotation with API keys
│   ├── caddy/                     # HTTPS entry point of a public demo and its image
│   ├── feedback_smoke.py          # Verify feedback and quality after service transitions
│   ├── monitoring_smoke.py       # Verify demo traffic in Prometheus
│   ├── prepare_model.py          # Verify and select the Compose model run
│   ├── model_state.py            # Export and restore the model volume
│   ├── recovery.py               # Package and verify release backups
│   ├── hosted_smoke.py            # Verify the demo inside one Streamlit app
│   ├── hosted_smoke.sh            # Run that check on the system of the free host
│   ├── public_smoke.py            # Verify the guest key and visitor limit
│   ├── public_smoke.sh            # Verify HTTPS and private services of a public demo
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
│   ├── simulator_smoke.py        # Verify simulated readings in the API and dashboard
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
│   ├── FEATURE_ENGINEERING.md     # Physical features for the next model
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
│   │   ├── security.py            # Key, role, rate, and body size checks
│   │   └── schemas.py             # Typed request and response schemas
│   ├── dashboard/
│   │   ├── access.py              # Guest mode, owner check, and visitor limit
│   │   ├── app.py                 # Navigation, API status, and page startup
│   │   ├── batch.py               # CSV checks, result table, and export
│   │   ├── client.py              # Service requests and error handling
│   │   ├── components.py          # Shared cards, prediction details, and summary tables
│   │   ├── explanation.py         # Contribution chart and table
│   │   ├── theme.py               # Logo and card styles
│   │   ├── trends.py              # Failure score, machine, drift, traffic, and latency charts
│   │   └── views/                 # One file for each dashboard page
│   ├── data/
│   │   ├── ai4i.py                # Benchmark source, path, and SHA-256
│   │   ├── feedback_snapshots.py  # Content-addressed feedback versions
│   │   ├── restore_ai4i.py        # Verified UCI archive restoration
│   │   └── validation.py          # AI4I schema and integrity checks
│   ├── features/
│   │   ├── physics.py             # Physical quantities and the documented AI4I rules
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
│   ├── access_keys.py             # CLI to create, list, and revoke API keys
│   ├── approve_feedback.py       # CLI for approval, staging verification, and rollback
│   ├── compare_boosting.py        # CLI for the boosting comparison
│   ├── compare_features.py        # CLI for the physical feature experiment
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
│   ├── hosted.py                  # Runs the demo services inside one Streamlit app
│   ├── simulator.py               # CLI that sends simulated machine readings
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
