# MachineGuard AI MLOps roadmap

MachineGuard uses the separation of data, feature engineering, models, serving, and observability demonstrated by the [PM2.5 Jakarta MLOps project](https://github.com/AlGibran18/MLOps-Prediksi-PM25-Jakarta). Its model evaluation follows the AI4I failure-classification protocol, with Average Precision and alert-budget comparisons.

## Milestones and acceptance criteria

| Milestone | Deliverable | Evidence required before moving on |
| --- | --- | --- |
| Benchmark foundation — implemented | AI4I CSV validation and SHA-256, EDA, stratified splits, feature pipeline, locked Python environment, and PR tests | Reproduce the source dataset checks and run the baseline and test suite from a clean checkout. |
| Supervised comparison — implemented through XGBoost | Logistic Regression, threshold and class-weight experiments, Decision Tree, Random Forest, and XGBoost | Reproduce mean CV AP and validation counts at the reference threshold and under the same false-alarm budget. |
| Final evaluation and model card — implemented | Score the selected XGBoost configuration and validation threshold and publish the [model card](../reports/XGBOOST_MODEL_CARD.md) | Reproduce the fixed-threshold test metrics and keep the earlier aggregate EDA exposure documented. |
| Dataset lineage — implemented | [DVC pointer and recovery guide](../data/README.md#dvc-versioning) for the original AI4I CSV | Restore the file in a fresh checkout, populate the cache, and verify the benchmark SHA-256. |
| Experiment tracking — implemented | [MLflow SQLite run history](EXPERIMENT_TRACKING.md) with data and code lineage and evaluation evidence | Reopen a run and verify the dataset version, source commit, fixed threshold, split-specific metrics, and model card. |
| Model artifact — implemented | [MLflow model bundle](EXPERIMENT_TRACKING.md#verify-a-saved-model) with the fitted pipeline, manifest, and validation predictions | Load the saved artifact in a fresh process and verify all 1,500 validation scores and threshold decisions against the original predictions. |
| Anomaly detection — implemented | [Isolation Forest experiment](../reports/ISOLATION_FOREST_VALIDATION.md) using a threshold set from no-failure training rows | Reproduce the score threshold and its validation alert overlap with the fixed XGBoost model. |
| Explainability — implemented | [TreeSHAP feature ranking and individual explanations](../reports/XGBOOST_EXPLAINABILITY.md) for the verified XGBoost artifact | Match the fitted feature order and reconstruct the raw margin on all 1,500 validation rows. |
| Inference API — implemented | [FastAPI prediction and readiness endpoints](INFERENCE_API.md) backed by a verified MLflow artifact | Match API scores and alerts to the local artifact, check malformed requests, and fail startup for missing or corrupt artifacts. |
| Dashboard — implemented | [Streamlit interface](DASHBOARD.md) that calls the prediction API | Display the returned score, alert, run ID, and decision threshold. Handle API validation errors and unavailability. |
| Compose runtime — implemented | [Docker Compose](DOCKER_COMPOSE.md) with model preparation, a persistent volume, and a CI smoke test | Start from a fresh checkout and compare dashboard output with the API. Recreate both containers and verify the score, decision, threshold, and run ID. |
| Registry integration — implemented | [GitHub Container Registry releases](GHCR.md) tagged by source commit and recorded by digest | Pull the exact published image on a fresh runner and verify predictions and volume persistence after recreating the services. |
| API monitoring — implemented | [Prometheus metrics and reproducible demo traffic](MONITORING.md) | Verify request counts, response duration, rejections, and prediction alerts against live API traffic. |
| Batch drift monitoring — implemented | [Feature and score distribution report](../reports/DRIFT_MONITORING.md) using a verified XGBoost artifact | Reproduce a fixed torque offset on the original validation rows and confirm that the other five input distributions stay identical in the paired comparison. |
| Release recovery — implemented | [Checksummed backup and restore](RECOVERY.md) of the model volume and recorded releases | Restore the current and previous verified model runs in a fresh environment and reject damaged archives before importing model resources. |
| Release security audit — implemented | [Trivy vulnerability audit and CycloneDX SBOM](SECURITY_AUDIT.md) for the application image | Account for OS and Python packages, resolve critical findings with available fixes, and verify that the published digest corresponds to the audited image. |
| Artifact provenance — implemented | [Signed build provenance and SBOM](ARTIFACT_PROVENANCE.md) for each new release image | Verify the image digest, repository, workflow, branch, commit, and exact audited SBOM from a fresh runner. Reject mismatched identity and digest policies. |
| Model registry and promotion — implemented | [MLflow model versions, champion alias, and validation quality gate](MODEL_REGISTRY.md) | Verify candidate artifacts against the original benchmark, reject weaker candidates, promote an eligible version, and restore the previous champion. |
| Registry-driven deployment — implemented | [Pinned registry champion selection, API model version, and deployment rollback](REGISTRY_DEPLOYMENT.md) | Deploy a verified champion, exercise an alias change and failed rollout, restore the prior healthy version, and recover the registry-backed deployment in a fresh Compose project. |
| Prediction logging and feedback — implemented | [Persistent prediction history, outcome labels, quality evaluation, and feedback exports](PREDICTION_FEEDBACK.md) | Verify unique prediction IDs, idempotent labels, rejection of conflicting feedback, source-specific metrics and export, and persistence through deployment changes and recovery. |
| Automated retraining — implemented | [Repeatable benchmark candidate pipeline and feedback data qualification](AUTOMATED_RETRAINING.md) | Verify dataset lineage, candidate artifact checks, evaluation and rejection, explicit eligible promotion, idempotent request retry, and source-specific feedback readiness. |
| Feedback dataset versioning and training — implemented | [Checksummed feedback snapshots and independently evaluated candidates](FEEDBACK_TRAINING.md) | Verify snapshot replay, exact predictor separation, fixed validation threshold, independent test metrics, artifact reload, and source-specific candidate registry isolation. |
| Champion-challenger and shadow evaluation — implemented | [Paired replay on independent labeled feedback](SHADOW_EVALUATION.md) | Verify independent prediction IDs and predictors, pinned model evidence, fixed thresholds, paired metrics and alert agreement, error isolation, and unchanged benchmark registry. |
| Controlled feedback promotion — implemented | [Human approval journal and source-specific staging alias](CONTROLLED_PROMOTION.md) | Reproduce shadow evidence, reject weak or stale candidates, record human decisions, verify staging, and recover interrupted approval changes without modifying the benchmark champion. |
| Approved feedback staging — implemented | [Digest-pinned staging API and deployment history](STAGING_DEPLOYMENT.md) | Verify the exact approval and artifact, compare API identity and prediction parity, block stale or revoked approvals, restore an approved prior release, and preserve the benchmark API. |
| Canary traffic splitting — implemented | [Approval-aware canary gateway](CANARY_DEPLOYMENT.md) | Verify pinned backend identity, deterministic routing, live fallback, explicit rearming, Prometheus metrics and benchmark isolation. |
| Canary outcome and rollout review — implemented | [Persistent outcome journal and independent rollout gate](CANARY_OUTCOME_EVALUATION.md) | Verify unique attempts and source labels, exclude duplicates and prior training/evaluation predictors, require sufficient coverage and quality, and record hold, advance or rollback review in MLflow. |
| Progressive canary rollout — implemented | [Evidence-bound traffic promotion and rollback](PROGRESSIVE_CANARY_ROLLOUT.md) | Verify sequential 10%, 25% and 50% stages, independent fresh cohorts, rejected stale and insufficient evidence, durable decisions, idempotent retry and Champion-only recovery. |
| Final model promotion — implemented | [Source-scoped production registry and full gateway deployment](FINAL_MODEL_PROMOTION.md) | Verify all three independent rollout reviews, production alias and model identity, healthy 100% routing, source isolation, previous-model or Champion rollback, interruption recovery and unchanged benchmark deployment. |
| Anomaly and explanation serving — implemented | [Verified detector artifact with anomaly, explanation, and analysis endpoints](INFERENCE_API.md#analyze-an-observation) | Reproduce the detector threshold and flags after reloading, reconstruct every served score for both model families, bind gateway explanations to the serving model, and preserve predictions when a detector or explanation is unavailable. |
| Dashboard enhancement — implemented | [Overview, predictive analysis, history, monitoring, and model registry pages](DASHBOARD.md#pages) in Streamlit | Compare every displayed analysis value with the API response, open every page against a live API, and cover unavailable services. |
| Final system audit — implemented | [High vulnerability review, container restrictions, serving parity, and performance](../reports/SYSTEM_AUDIT.md) | Remove unneeded system packages, attribute every remaining High vulnerability, reject malformed input, match all 1,500 served validation results with the saved artifacts, and repeat the Compose lifecycle checks. |
| Documentation and release 1.0 — implemented | [Demo guide](DEMO.md), [operations guide](OPERATIONS.md), [portfolio summary](PORTFOLIO.md), and [changelog](../CHANGELOG.md) | Follow the demo from a clean checkout, verify every documented link and command, and release only a verified commit and image. |

The [architecture](ARCHITECTURE.md) describes the boundaries between these components. The [evaluation protocol](PREPROCESSING.md#evaluation-protocol) applies to any new classifier or decision threshold.

## Possible extensions after version 1.0

These ideas are outside version 1.0 and need their own data, scope, and evaluation.

| Extension | What it needs first |
| --- | --- |
| Remaining Useful Life estimation | A run-to-failure time-series dataset, such as NASA C-MAPSS, and a separate evaluation design |
| Field evaluation | Labeled readings from real equipment and calibrated failure scores |
| Live sensor integration | A streaming source such as MQTT or OPC UA and input quality checks. A [simulator](DOCKER_COMPOSE.md#simulate-machines) covers the demo. |
| Deep learning models | A sequence dataset where they can be compared fairly with the current benchmark |
| Deployment on several servers | Shared request limits and storage, user accounts, and redundancy. [HTTPS, guest mode, and an owner login](ONLINE_DEMO.md) for one server are in place. |
| Extended backup | Consistent snapshots of feedback datasets, the canary journal, and host traffic history |

## Review and promotion

1. Record the dataset hash, split seed, and model configuration for every benchmark run.
2. Review ranking and alert counts together. Decide on a classifier and threshold before final scoring.
3. Use the final evaluation and model card as evidence for the model artifact selected for demo serving.
4. Promote serving changes through tests that verify the artifact, API contract, and container health. Track latency, errors, and drift as separate signals.
