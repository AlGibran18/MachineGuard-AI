# MachineGuard AI architecture

## Implemented benchmark pipeline

```mermaid
flowchart LR
    CSV["AI4I 2020 CSV"] --> Load["Validate schema and record SHA-256"]
    Load --> Split["Stratified 70/15/15 split"]
    Split --> Training["Training and shared five-fold CV"]
    Training --> Model["Fitted feature and model pipeline"]
    Model --> Validation["Validation ranking and alert budgets"]
    Split --> Validation
    Split --> Heldout["Final test scoring at the frozen threshold"]
    Model --> Heldout
    Validation --> Report["Reproducible JSON and benchmark reports"]
    Heldout --> Report
    Report --> Tracking["MLflow SQLite run and evidence"]
    Model --> Artifact["Fitted pipeline and manifest"]
    Tracking --> Artifact
    Artifact --> Verify["Reload in a separate process and check validation parity"]
    Validation --> Verify
    Verify --> Explain["TreeSHAP explanations on the original validation split"]
    Verify --> Serve["FastAPI readiness and prediction endpoints"]
    Serve <-->|"HTTP"| Dashboard["Streamlit operating form and result"]
    Serve -->|"Metrics scrape"| Prometheus["Prometheus service metrics"]
    Split --> Reference["Training rows without recorded failures"]
    Reference --> Detector["Fit Isolation Forest and set reference threshold"]
    Detector --> Overlap["Compare alerts on the validation split"]
    Validation --> Overlap
```

| Layer | Responsibility | Implementation |
| --- | --- | --- |
| Data | Recover the DVC-tracked UCI CSV, verify its SHA-256, and validate schema, readings, labels, and duplicate predictors. | [DVC recovery](../data/README.md#dvc-versioning) · [Dataset validation](../src/data/validation.py) |
| Features | Select six candidate inputs and the recorded target. Split stratified rows and construct the unfitted encoder and scaler. The current classifier also calculates three physical features. | [Schema](../src/features/schema.py) · [Preprocessing](../src/features/preprocessing.py) · [Physical features](../src/features/physics.py) |
| Models | Construct the Logistic Regression reference and tree candidates. Compare XGBoost with Random Forest. | [Reference pipeline](../src/models/logistic.py) · [Tree comparison](../src/compare_tree_models.py) · [XGBoost comparison](../src/compare_boosting.py) |
| Evaluation | Reuse the same five training folds, compare validation alert thresholds under a common budget, and score the selected model on test. | [Shared evaluation](../src/models/evaluation.py) · [Final scoring](../src/evaluate_final.py) |
| Verification | Install the Python 3.12 lock and run the automated tests. | [GitHub Actions workflow](../.github/workflows/tests.yml) |
| Evidence | Document benchmark results, experiment commands, and evaluation limits. | [Reports](../reports) · [Evaluation protocol](PREPROCESSING.md#evaluation-protocol) |
| Experiment tracking | Record data and code lineage, fixed parameters, validation and test metrics, and evidence in a local SQLite store. | [MLflow tracking](EXPERIMENT_TRACKING.md) |
| Model artifact | Keep fitted preprocessing and XGBoost together in an MLflow run. Verify the manifest and reproduce scores and alert decisions on the validation split after reloading. | [Model verification](EXPERIMENT_TRACKING.md#verify-a-saved-model) |
| Model registry | Register verified model runs, recompute validation metrics, evaluate candidates against the champion, and re-verify the previous version during rollback. | [Registry and promotion gate](MODEL_REGISTRY.md) |
| Registry deployment | Resolve a champion into a pinned model version, run, and gate evidence. Verify the release revision and artifact, expose the version through the API, and record the healthy deployment. | [Registry deployment](REGISTRY_DEPLOYMENT.md) |
| Prediction feedback | Persist successful predictions, associate independently supplied outcomes, and calculate labeled quality by run, version, threshold, and source. Export labeled feedback with model lineage for later data review. | [Prediction logging and feedback](PREDICTION_FEEDBACK.md) |
| Batch analysis and simulator | Score, check, and explain up to 500 observations in one pass per model. An optional client sends synthetic machine readings, and each stored prediction keeps its source. | [Batch route](INFERENCE_API.md#analyze-many-observations) · [Simulator](DOCKER_COMPOSE.md#simulate-machines) |
| Automated retraining | Validate benchmark and optional feedback export, train and verify a registered candidate, evaluate its metrics, and record an explicitly requested promotion. | [Retraining pipeline](AUTOMATED_RETRAINING.md) |
| Feedback dataset and training | Version the original labeled export by checksum, deduplicate predictor groups, fit candidates on feedback, evaluate holdouts, and register eligible candidates by source in MLflow. | [Feedback dataset and candidate training](FEEDBACK_TRAINING.md) |
| Champion-challenger shadow replay | Pin and verify both models, evaluate a separate feedback cohort using their fixed decision thresholds, and log paired performance, alert agreement and replay latency. | [Shadow evaluation](SHADOW_EVALUATION.md) |
| Controlled feedback promotion | Reproduce independent shadow evidence, persist explicit review decisions in MLflow, and reconcile a source-specific approved staging alias with its approval journal for verification and rollback. | [Controlled promotion](CONTROLLED_PROMOTION.md) |
| Approved feedback staging | Launch a separate Compose API from a pinned approved selection, verify its health and score parity, check approval validity during requests, and record healthy staging releases for controlled restoration. | [Staging deployment](STAGING_DEPLOYMENT.md) |
| Canary traffic splitting | Route an explicit percentage of traffic between the verified serving Champion and approved staging Challenger, pin identities, disable Challenger routing on failures, and monitor assignments and outcomes. | [Canary deployment](CANARY_DEPLOYMENT.md) |
| Canary outcome evaluation | Persist rollout attempts and source-scoped outcomes, qualify independent traffic cohorts, check current approval and performance, and record checksummed rollout review evidence in MLflow. | [Rollout evaluation](CANARY_OUTCOME_EVALUATION.md) |
| Progressive canary rollout | Require current stage evidence and an explicit operator decision to advance from 10% to 25% to 50%, validate a drained journal, record traffic changes and recover to Champion-only mode. | [Progressive rollout](PROGRESSIVE_CANARY_ROLLOUT.md) |
| Final model promotion | Verify the three independent managed cohorts, record the source-specific production alias and release decision, serve through an internal pinned backend, and restore a previous verified release or the benchmark fallback. | [Final model promotion](FINAL_MODEL_PROMOTION.md) |
| Anomaly detection | Fit Isolation Forest and its threshold using training rows without recorded failures. Compare its validation alerts with fixed XGBoost alerts. | [Detector](../src/anomaly/isolation_forest.py) · [Validation report](../reports/ISOLATION_FOREST_VALIDATION.md) |
| Explainability | Use the fitted feature names from the verified XGBoost artifact. Reconstruct validation margins with TreeSHAP and report global and individual contributions. | [TreeSHAP report](../reports/XGBOOST_EXPLAINABILITY.md) |
| Analysis serving | Persist the detector under a verified registry alias. Return anomaly results and explanations that reproduce the score of the model that served the request. | [Analysis API](INFERENCE_API.md#analyze-an-observation) · [Detector artifact](../src/anomaly/artifacts.py) |
| Serving | At startup, check the verified run and artifact digests. Keep the fitted pipeline in memory and return predictions with its threshold and run ID. | [FastAPI contract](INFERENCE_API.md) |
| API security | Check the key, role, request rate, and body size before a request reaches a model. Store only key digests. | [API security](API_SECURITY.md) |
| Dashboard | Send form readings to the analysis endpoint. Show failure risk, anomaly results, feature contributions, filtered prediction history, model performance, live drift, API traffic, registry evidence, and the state of each serving stage in the browser. | [Streamlit setup](DASHBOARD.md) |
| API monitoring | Export request counts, response duration, and prediction alerts. Prometheus scrapes the API on the Compose network. | [Monitoring guide](MONITORING.md) |
| Batch drift monitoring | Reconstruct the training and validation partitions using the verified run. Compare feature and score distributions before and after a simulated torque offset on the validation rows. | [Drift report](../reports/DRIFT_MONITORING.md) |
| Compose runtime | Prepare a verified MLflow run at a stable volume path. Start the dashboard after the API is healthy and publish the dashboard port. | [Compose setup](DOCKER_COMPOSE.md) |

The data loader and feature pipeline share the same feature names and units. `UDI`, `Product ID`, and failure-mode flags stay outside classifier inputs. Existing CLI modules call the reusable components directly.

## Runtime architecture

Docker Compose runs one shared application image for model preparation, the APIs, and the dashboard. Only the ports shown with a number are published, and they bind to the loopback interface. The optional HTTPS proxy is the one exception.

```mermaid
flowchart LR
    User(["Operator browser"]) --> UI["Dashboard :8501"]
    UI --> API["Benchmark API"]
    Client(["API client"]) --> Gateway["Canary gateway :8002"]
    subgraph Serving
        API --> Classifier["Failure classifier"]
        API --> Detector["Anomaly detector"]
        API --> Explainer["Verified explanation"]
        Gateway --> API
        Gateway --> Staging["Staging API :8001"]
        Gateway --> Production["Production API"]
    end
    Prepare["Model preparation"] --> State[("Model volume")]
    State --> API
    State --> Staging
    State --> Production
    API --> History[("Prediction history")]
    Gateway --> Journal[("Canary journal")]
    Prometheus["Prometheus :9090"] -->|"scrapes"| API
    Prometheus -->|"scrapes"| Gateway
    Prometheus --> Alerts["Alertmanager :9093"]
    Grafana["Grafana :3000"] --> Prometheus
```

The optional simulator is a client of the benchmark API and starts only with the `simulator` profile. The optional `public` profile adds an [HTTPS proxy](ONLINE_DEMO.md) that shares a network only with the dashboard. The dashboard always sends predictions to the benchmark API and only reads the health route of the other serving stages. It also reads traffic history and firing alerts from Prometheus when the monitoring services run. The staging, canary, and production services start only for the feedback model lifecycle, and the monitoring services start with the `monitoring` profile.

## Release architecture

```mermaid
flowchart LR
    PR["Pull request"] --> Tests["Python tests and serving parity"]
    PR --> Candidate["Candidate image"]
    Candidate --> Audit["Vulnerability audit and SBOM"]
    Audit --> Lifecycle["Compose, registry, staging, and recovery checks"]
    Lifecycle --> Main["Merge to main"]
    Tests --> Main
    Main --> Release["Build, test, and audit the release image"]
    Release --> Registry["Publish by digest"]
    Registry --> Sign["Sign provenance and SBOM"]
    Sign --> Verify["Verify on a fresh runner"]
```

## Contracts

- **Artifact contract.** Store the fitted preprocessing pipeline with the classifier. Record the feature schema, dataset version and SHA-256, source commit, dependency versions, evaluation split, and decision threshold. Check that the serialized artifact reproduces the local pipeline predictions.
- **Inference contract.** Validate the same six input features at the API boundary. Return the model identifier, threshold, and failure score. Anomaly scores describe a separate task. An explanation comes from the pipeline that produced the score and must reproduce it.
- **Runtime contract.** Package the local demo with Docker Compose. Check startup, health, and a representative inference request. Keep runtime files and credentials outside Git.
- **Monitoring contract.** Measure service health, latency, and errors alongside feature and score drift. Estimate post-deployment model quality only when labeled outcomes are available.

AI4I supports a synthetic, observation-level benchmark. The serving target is a portfolio demo for maintenance decision support, with the same scope stated in the [project charter](PROJECT_CHARTER.md).

The [MLOps roadmap](MLOPS_ROADMAP.md) maps these components to their deliverables and verification checks. The [operations guide](OPERATIONS.md) lists the commands for running them.
