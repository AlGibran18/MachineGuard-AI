# Changelog

## 1.1.0

A stronger failure model, protected APIs, batch and live views in the dashboard, and a free online demo.

### Machine learning

- Add mechanical power, temperature difference, and torque-wear load to the failure classifier. Test Average Precision rises from 0.7510 to 0.8226, detected failures from 37 to 44 of 51, and false alarms fall from 14 to 11. This is the second use of the test split.
- Change the alert threshold from 0.2691 to 0.1695. The API input is unchanged.
- Return the three calculated values in explanations and mark them as calculated in the dashboard. A registry can still load, explain, and roll back to a version 1.0 model.

### API and security

- Add optional API keys with `viewer`, `operator`, and `guest` roles to all four APIs. Guests can analyze readings but never store them. The APIs store only digests, and keys can be replaced without a restart.
- Limit every client to 600 requests per minute and every request body to 16 KB, or 256 KB for a batch. Both limits are active by default.
- Add `POST /analyze/batch` for up to 500 readings and a `save` parameter for `POST /analyze`.
- Count blocked requests in Prometheus and show them in Grafana.

### Dashboard

- Add a **Batch Analysis** page that ranks CSV rows by failure score. Rows with a problem are reported with their reason, and results are saved only on request.
- Add a sensor simulator as an optional Compose profile and a **Live Machines** page with the score and trend of each virtual machine.
- Store the source and optional machine name of each prediction, and filter the history by both. Existing databases gain the columns at startup and keep their rows.
- Share the charts of the live view between its viewers and turn off the forced memory cleanup of Streamlit. With 20 viewers, the median refresh fell from 888 ms to 130 ms.

### Online demo

- Add an entry point that runs the whole guest demo inside one Streamlit app, for free hosting on Streamlit Community Cloud. The [live demo](https://machineguard-algibran.streamlit.app) runs this way.
- Add an optional HTTPS entry point for your own server. Visitors use the dashboard as guests, and only the signed-in owner can store data.
- Build the HTTPS proxy from source with patched dependencies and no operating system. High vulnerabilities fall from 13 in the official Caddy image to 1, which has no fix yet.

### Operations and documentation

- Keep a canary rollout active when a backend is busy or rejects the gateway key.
- Limit container logs to 30 MB per service.
- Rewrite the README around the problem, results, design decisions, and limitations, and add a recorded tour of the dashboard.
- Move the experiment commands and repository structure to the development guide.

## 1.0.0

The first complete release of MachineGuard AI, a predictive maintenance benchmark with a reproducible path from experiments to controlled model serving.

### Machine learning

- Validated and versioned AI4I 2020 dataset with a fixed 70/15/15 stratified split.
- XGBoost failure classifier with a frozen alert threshold. Test Average Precision is 0.7510, with 37 of 51 recorded failures detected and 14 false alarms.
- Isolation Forest anomaly detector with a threshold from training rows without recorded failures.
- Exact TreeSHAP explanations for XGBoost and coefficient contributions for Logistic Regression.

### Serving

- FastAPI endpoints for prediction, explanation, anomaly detection, and combined analysis.
- Read-only endpoints for the deployment, registry version evidence, promotion state, and live drift.
- Streamlit dashboard with pages for the overview, predictive analysis, prediction history, model monitoring, and model registry. Every stored prediction opens with its readings, results, and explanation.
- Persistent prediction history with anomaly results, filters, outcome feedback, and quality reports. Existing history databases gain the anomaly columns at startup.

### MLOps

- MLflow tracking, verified model artifacts, model registry, and a promotion gate.
- Candidate retraining, versioned feedback datasets, and shadow evaluation.
- Human approval, staging, progressive canary traffic, final promotion, and rollback.
- Prometheus metrics, Grafana dashboard, operational alerts, a batch drift report, and a live drift comparison with the training inputs.

### Release engineering

- Docker Compose stack with restricted application containers. MLflow and Streamlit usage reporting is disabled in the image.
- Release images with a vulnerability audit, CycloneDX SBOM, and signed provenance.
- Release rollback, checksummed backup, and disaster recovery.

### Known limitations

- The AI4I dataset is synthetic. The results do not establish performance on real equipment.
- The API has no authentication, rate limit, or request size limit.
- Backups do not include feedback snapshots, the canary journal, or host traffic history.
- The base image has 16 High vulnerabilities without a Debian fix, reviewed in the [system audit](reports/SYSTEM_AUDIT.md).
