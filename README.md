# MachineGuard AI
### AI-Powered Predictive Maintenance & MLOps Platform

**A predictive-maintenance benchmark and a reproducible path from model experiments to serving.**

MachineGuard AI estimates whether an operating-condition observation is associated with a recorded machine failure. Version 1 uses the synthetic **AI4I 2020 Predictive Maintenance Dataset**. The benchmark supports comparison on this dataset. Field reliability and Remaining Useful Life prediction require separate data and evaluation.

[Run the benchmark](#getting-started) · [Inference API](#inference-api) · [Dashboard](#dashboard) · [Docker Compose](#docker-compose) · [Monitoring](#monitoring) · [Operational alerts](docs/MONITORING.md#operational-alerts) · [Repository structure](#repository-structure) · [Architecture](docs/ARCHITECTURE.md) · [MLOps roadmap](docs/MLOPS_ROADMAP.md)

## Current milestone

The benchmark pipeline validates the original CSV and records its SHA-256, creates a deterministic 70/15/15 stratified split, and fits preprocessing inside each training fold. The experiment commands compare Logistic Regression, Decision Tree, Random Forest, and XGBoost. Pull requests run the Python tests in GitHub Actions.

XGBoost was selected for final scoring. The table shows results on the validation split with a budget of at most 20 false alarms.

| Model | Mean training CV AP | Validation AP | Detected failures (of 51) | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4790 | 0.3844 | 21 | 20 |
| Decision Tree | 0.4065 | 0.4509 | 9 | 3 |
| Random Forest | 0.7182 | 0.6796 | 35 | 19 |
| XGBoost | **0.7450** | **0.7602** | **38** | **14** |

See the [tree comparison](reports/TREE_MODEL_COMPARISON.md) and [XGBoost comparison](reports/XGBOOST_COMPARISON.md) for configurations, evaluation caveats, and reproduction commands.

**Final test result.** With the threshold fixed on validation, XGBoost achieved **0.7510 Average Precision** and detected **37 of 51 recorded failures**, with **14 false alarms**. The [model card](reports/XGBOOST_MODEL_CARD.md) reports the full test results and their limits under the [evaluation protocol](docs/PREPROCESSING.md#evaluation-protocol).

**Anomaly detection.** Isolation Forest flagged **22 of 1,500 validation observations** using a threshold based on training rows without recorded failures. Two of the 22 had recorded failures, and XGBoost also flagged both. The [Isolation Forest report](reports/ISOLATION_FOREST_VALIDATION.md) describes the threshold, alert overlap, and interpretation.

**Model explanations.** TreeSHAP explains the verified XGBoost artifact on all **1,500 validation observations**. Torque, tool wear, and rotational speed had the largest mean absolute contributions. The [explainability report](reports/XGBOOST_EXPLAINABILITY.md) shows the feature ranking, three individual predictions, and the reconstruction checks.

**Anomaly and explanation API.** FastAPI serves the persisted detector and explains each score with the model that produced it. `POST /analyze` returns the prediction, its explanation, and the separate anomaly result in one response. [Request examples and response fields](docs/INFERENCE_API.md#analyze-an-observation)

## Getting started

Use Python 3.12 and restore the original CSV with `python -m src.data.restore_ai4i`. The command checks the benchmark SHA-256 and writes the CSV to `data/raw/ai4i2020.csv`. The dev container installs the locked benchmark dependencies. In a local Python 3.12 environment, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m src.data.restore_ai4i
python -m pytest -q
python -m src.compare_boosting
```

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

## Dataset versioning

The original CSV is tracked by [a DVC pointer](data/raw/ai4i2020.csv.dvc). A fresh checkout can recover the verified bytes from UCI and seed its local DVC cache. The [dataset guide](data/README.md#dvc-versioning) shows how to install the optional DVC tooling and restore the dataset from a populated cache.

## Experiment tracking

The optional MLflow environment records the fixed XGBoost run in local SQLite. It keeps the fitted preprocessing and classifier together in a Skops artifact, alongside the DVC version, Git revision, model card, and frozen alert threshold. A separate Python process reloads the artifact and verifies scores and alert decisions on all 1,500 validation rows. Follow the [tracking guide](docs/EXPERIMENT_TRACKING.md) to install the locked dependencies and verify a saved run.

## Model registry and promotion

Register verified MLflow model versions and initialize the fixed XGBoost model as `champion`. Evaluate candidates on the original validation split using Average Precision, detected failures, and the 20-false-alarm budget. Promotion records the evaluation and previous champion, and rollback re-verifies that version. CI exercises a rejected Logistic Regression candidate and an eligible XGBoost candidate. [Model Registry and Codespaces workflow](docs/MODEL_REGISTRY.md)

Deploy a registry champion from the Compose model volume with `bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --champion --monitoring`. The launcher pins the model version, run ID, and eligible gate evidence, checks readiness, and records the healthy selection for rollback. The API and dashboard expose the deployed version. [Registry-driven deployment and Codespaces guide](docs/REGISTRY_DEPLOYMENT.md)

## Inference API

FastAPI loads a finished, verified MLflow model at startup and keeps the fitted pipeline in memory. `GET /health` reports readiness and the run ID. `POST /predict` validates six AI4I features and returns the failure probability, alert decision, threshold, and model run ID. Set `MACHINEGUARD_MODEL_RUN_ID` before starting Uvicorn. [Local setup and request examples](docs/INFERENCE_API.md)

| Endpoint | Result |
| --- | --- |
| `POST /predict` | Failure score, alert, threshold, and model identity |
| `POST /explain` | The same score with verified contributions from the serving model |
| `POST /detect-anomaly` | Isolation Forest score, threshold, flag, and detector identity |
| `POST /analyze` | Prediction, explanation, and anomaly result in one response |

XGBoost explanations use exact TreeSHAP, and Logistic Regression explanations use coefficient contributions to the log-odds. The API withholds an explanation that does not reproduce the served score. Through the canary gateway, `/analyze` explains the backend that served the request, including after a fallback.

## Dashboard

![MachineGuard dashboard with failure risk, anomaly check, and feature contributions](docs/images/dashboard.png)

The Streamlit dashboard sends one AI4I observation to `POST /analyze` and shows three results from the same response.

- **Failure risk** shows the score, alert threshold, and decision.
- **Anomaly check** compares the readings with training rows without recorded failures, separately from failure risk.
- **Feature contributions** show which readings raised or lowered the score, with units and a table of the exact values.

A second tab contains prediction history, outcome feedback, and quality from labeled feedback. Start FastAPI first, then open the dashboard from a second terminal. [Setup and troubleshooting](docs/DASHBOARD.md)

## Prediction logging and feedback

Successful predictions are stored with their unique ID, UTC timestamp, readings, score, alert threshold, and model identity in persistent SQLite. The dashboard provides paginated history and outcome feedback. Quality reports use labeled observations grouped by model and feedback source, with source-specific CSV exports and SHA-256 checksums for future candidate training. [Prediction history and feedback guide](docs/PREDICTION_FEEDBACK.md)

## Automated retraining

Run the benchmark candidate pipeline with `python -m src.retrain_candidate --initialize-champion --request-id ai4i-review`. The command verifies the original dataset, trains and verifies a validation-only candidate, registers the model, and evaluates it against the champion. Use `--promote` for an explicitly requested eligible promotion. Repeated request IDs reuse the recorded result. A separate feedback readiness check reviews export integrity, label coverage, duplicate predictors, and benchmark overlap. GitHub Actions exercises the isolated retraining lifecycle. [Automated retraining guide](docs/AUTOMATED_RETRAINING.md)

## Feedback dataset versioning and training

Create a SHA-256-addressed snapshot from a qualified feedback export with `python -m src.version_feedback --feedback feedback/observed.csv`. Train a candidate with `python -m src.train_feedback --snapshot-id SNAPSHOT_SHA256 --observed-review review-001`, or use `--allow-demo` for a qualified demo snapshot. The pipeline deduplicates identical readings, uses independent stratified training, validation, and test partitions, and checks both holdouts against an alert budget and performance criteria. MLflow records the snapshot, metrics, and reloaded model verification. Eligible candidates enter source-specific candidate registries. [Feedback training guide](docs/FEEDBACK_TRAINING.md)

## Champion-challenger evaluation and shadow testing

Create an independent feedback export with `python -m src.export_feedback --source observed --output feedback/shadow-observed.csv --exclude-snapshot-id TRAINING_SNAPSHOT_SHA256`, then version it with `python -m src.version_feedback`. Run `python -m src.evaluate_shadow --snapshot-id EVALUATION_SNAPSHOT_SHA256 --challenger-version 1 --observed-review independent-review-001` to compare the pinned AI4I champion with a verified feedback candidate. The offline replay scores identical observations using both saved thresholds, records ranking, alert agreement and inference latency, and evaluates a quality gate. Challenger failures are isolated from the primary result. MLflow records aggregate evidence in source-specific shadow experiments. The serving champion remains controlled by the existing deployment workflow. [Shadow evaluation guide](docs/SHADOW_EVALUATION.md)

## Controlled model promotion and approval

After an eligible shadow evaluation, record a reviewer decision with `python -m src.approve_feedback --source observed approve --request-id review-001 --shadow-run-id SHADOW_RUN_ID --reviewer Reviewer --reason "Independent evidence reviewed"`. The workflow reproduces the shadow evidence, checks current model identities, and records a checksummed decision in MLflow before selecting the source-specific approved staging alias. Use `status` and `stage` to verify the selection, and `reject`, `revoke`, or `rollback` to record controlled decisions. Demo approvals use `--source demo --allow-demo` in the separate demo registry. [Controlled promotion guide](docs/CONTROLLED_PROMOTION.md)

## Approved model staging deployment

Use `python3 docker/run_staging.py "$MACHINEGUARD_IMAGE" --source observed` to launch the approved feedback model through the isolated Compose staging API on port 8001. The launcher reverifies the approval and artifact, pins the exact model identity and checks API prediction parity before recording a healthy deployment. Staging rejects revoked, replaced or stale approvals and supports a verified rollback with `--rollback`. Use `--source demo --allow-demo` for synthetic testing. [Staging deployment guide](docs/STAGING_DEPLOYMENT.md)

## Canary deployment and traffic splitting

After a verified staging deployment, run `python3 docker/run_canary.py --source observed --percentage 10` to launch the isolated prediction gateway on port 8002. Use `--source demo --allow-demo` for a controlled demo project. Request IDs receive deterministic routing assignments, responses identify the serving model, and stale approvals, identity mismatches or Challenger failures latch routing back to the Champion. Prometheus records assignments, serving routes, alerts, latency, errors and fallbacks. [Canary deployment guide](docs/CANARY_DEPLOYMENT.md)

## Canary outcome evaluation and rollout gate

Each canary response includes a unique event ID and rollout ID. Submit independently collected outcomes through `/predictions/{canary_event_id}/feedback` and inspect the persistent rollout history. Run `python -m src.evaluate_canary --rollout-id ROLLOUT_ID --observed-review review-001` against the corresponding journal and MLflow store. The gate checks independent outcome coverage, original and current approval evidence, quality, latency and fallback, then records an advance, hold or rollback review in MLflow. [Canary outcome evaluation guide](docs/CANARY_OUTCOME_EVALUATION.md)

## Progressive canary rollout

Start at 10% Challenger traffic and explicitly advance to 25% and 50% using a current successful MLflow outcome review, an operator request ID, reviewer, and reason. The launcher verifies the active cohort and pinned identities, drains the old gateway, replays the frozen evidence and approval, and checks the new rollout before recording the applied change. Each traffic stage requires independent observations. Use `python3 docker/run_canary.py --history` to inspect the persistent action journal and `--rollback` with explicit request metadata to return to Champion-only traffic, including when staging approval is revoked. [Progressive rollout and rollback guide](docs/PROGRESSIVE_CANARY_ROLLOUT.md)

## Final model promotion

After the managed 50% canary stage passes its independent outcome review, explicitly request `python3 docker/run_canary.py --source observed --percentage 100 --review-run-id REVIEW_RUN_ID --request-id final-001 --reviewer reviewer-name --reason 'Reviewed all traffic stages'`. The final gate verifies the 10%, 25% and 50% cohorts, creates a source-scoped MLflow `production` alias and starts an internal, pinned production API. The gateway assigns all new traffic to the promoted model and reports its promotion ID. Operational failures latch back to the benchmark Champion; `--rollback-final` restores the previous verified production release or Champion-only serving. [Final model promotion and rollback guide](docs/FINAL_MODEL_PROMOTION.md)

## Docker Compose

Build the shared image, prepare a verified model, and start the two services from the repository root.

```bash
docker compose build api
docker compose run --rm prepare-model
docker compose up --wait
```

Open the dashboard on port `8501`. The first setup writes the verified MLflow run to a named volume. Subsequent starts reuse that run. The CI smoke test recreates both containers and checks that the prediction and run ID match before and after recreation. [Compose setup and troubleshooting](docs/DOCKER_COMPOSE.md)

The monitoring profile also loads Prometheus alerts for an unreachable API scrape target and a sustained increase in prediction server errors. The Compose smoke test verifies that the availability alert fires during a test outage and clears after recovery. [Operational alerts and Codespaces instructions](docs/MONITORING.md#operational-alerts)

CI also publishes a `linux/amd64` demo image to GitHub Container Registry. After checking out the matching release commit, start the published image and monitoring services with one command.

```bash
image='ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
python3 docker/verify_attestations.py "$image" "$(git rev-parse HEAD)" && \
  bash docker/run_demo.sh "$image" --monitoring
```

The launcher checks the image revision before starting Compose and reuses the selected verified model on repeat starts. It records a release only after Compose is healthy and the API reports the expected model run. Use `--status` to inspect the last two healthy releases and `--rollback` from the matching previous checkout to restore its exact model. CI tests a release upgrade, an unhealthy deployment, and a rollback that restores the original prediction. [Upgrade and rollback in Codespaces](docs/GHCR.md#upgrade-and-rollback)

Create a portable backup with `python3 docker/recovery.py backup backups/machineguard-release.zip`. The recovery command checks the archive and restores the saved model and release history in a new Compose project. [Backup and disaster recovery](docs/RECOVERY.md)

CI scans each candidate and release application image (Python 3.12 on Debian Trixie) for OS and Python dependency vulnerabilities with Trivy. Its audit artifacts include a CycloneDX Software Bill of Materials (SBOM), the vulnerability report, and an image-linked summary listing all critical findings and each unique High vulnerability. The release gate requires all reported critical vulnerabilities with available fixes to be resolved. [Image security audit and SBOM](docs/SECURITY_AUDIT.md)

The final system audit reviews the High vulnerabilities, container restrictions, and API input handling. It also compares all 1,500 served validation results with the saved artifacts and reports API latency, throughput, and memory. [System audit and performance](reports/SYSTEM_AUDIT.md)

Release CI uses GitHub OIDC to create signed build provenance and SBOM attestations for the audited GHCR image digest. A fresh runner verifies both attestations against the expected workflow and source commit, compares the signed inventory with the original audit, and rejects mismatched identities and digests. [Artifact verification and Codespaces instructions](docs/ARTIFACT_PROVENANCE.md)

## Monitoring

After preparing the model in Docker Compose, start the optional monitoring profile.

```bash
docker compose --profile monitoring up --no-build --wait
```

Open the **MachineGuard API** dashboard in Grafana on port `3000` to view scrape status, prediction requests by HTTP status, errors, p95 latency, and model alerts. Replay demo traffic to verify the metrics in Prometheus and Grafana. In Codespaces, forward port `3000` with **Private** visibility. [Monitoring setup and demo](docs/MONITORING.md)

Alertmanager on port `9093` groups operational alerts and sends firing and recovery notifications to a local demo webhook. Forward port `9093` with **Private** visibility in Codespaces. [Alert delivery demo](docs/MONITORING.md#alert-delivery-demo)

The batch drift experiment compares the original AI4I training split, original validation, and a copy of validation with a **+10 Nm** torque offset. With the same verified XGBoost artifact and frozen alert threshold, the simulated offset increased the validation alert count from **52 to 182** out of 1,500 rows. [Drift results and reproduction steps](reports/DRIFT_MONITORING.md)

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
│   ├── ARCHITECTURE.md            # Implemented pipeline and target runtime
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
│   ├── images/                    # Dashboard screenshot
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
│   │   ├── canary.py              # Approval-aware routing and fallback gateway
│   │   ├── metrics.py             # Request, latency, and alert metrics
│   │   └── schemas.py             # Typed request and response schemas
│   ├── dashboard/
│   │   ├── app.py                 # Analysis form, results, history, and feedback
│   │   ├── client.py              # FastAPI requests and error handling
│   │   └── explanation.py         # Contribution chart and table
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
│   │   └── canary_feedback.py     # Persistent canary rollout and outcome journal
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
├── LICENSE
└── README.md
```

The existing imports from `src.dataset`, `src.preprocessing`, and `src.model_comparison` remain available.

## Development roadmap

The benchmark, model verification, FastAPI service, and Streamlit dashboard are available as a Compose stack and a registry image. CI verifies API metrics with demo traffic. The dashboard presents failure risk, anomaly results, and explanations from the API. The batch drift report measures input and score distributions with the verified model. [MLOps roadmap](docs/MLOPS_ROADMAP.md)

## Dataset and license

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) is distributed under CC BY 4.0. The source code is under [MIT](LICENSE). Dataset handling and attribution are documented in the [dataset guide](data/README.md).
