# MachineGuard AI — Planned Architecture

This document describes the intended Version 1 architecture. Components will be implemented incrementally; the diagram is a plan, not a claim that all services already exist.

## High-level workflow

```mermaid
flowchart TD
    A["AI4I 2020 CSV"] --> B["Data validation and EDA"]
    B --> C["Preprocessing and feature pipeline"]
    C --> D["Supervised failure-risk classifier"]
    C --> E["Isolation Forest anomaly detector"]
    D --> F["Failure probability / risk output"]
    E --> G["Anomaly score"]
    D --> H["SHAP explanations"]
    F --> I["FastAPI service"]
    G --> I
    H --> I
    I --> J["Streamlit dashboard"]
    C --> K["DVC: data versioning"]
    D --> L["MLflow: experiment and model tracking"]
    M["GitHub Actions: CI checks"] --> C
    M --> D
    J --> N["Prediction and feedback records"]
    N --> O["Evidently: monitoring (planned)"]
```

## Component responsibilities

| Component | Responsibility | Planned tool |
|---|---|---|
| Data ingestion | Obtain and load the benchmark dataset | UCI dataset, Pandas |
| Data validation | Check schema, types, missing values, duplicates, and ranges | Pandas; validation tooling may be added later |
| Preprocessing | Encode categorical inputs and scale/transform data when required | scikit-learn |
| Failure-risk model | Predict the binary `Machine failure` target | scikit-learn, XGBoost |
| Anomaly detection | Assign anomaly scores to unusual operating profiles | Isolation Forest |
| Explainability | Explain supervised model predictions | SHAP |
| Experiment tracking | Track parameters, metrics, and model artifacts | MLflow |
| Data versioning | Track dataset versions and pipeline inputs | DVC |
| API | Serve validated prediction requests | FastAPI |
| User interface | Display predictions, anomaly scores, and explanations | Streamlit |
| CI/CD | Run automated checks on repository changes | GitHub Actions |
| Monitoring | Inspect prediction/data quality and drift when operational data exists | Evidently |
| Persistence | Store application records if required | PostgreSQL |

## Design principles

- Keep data preparation and inference preprocessing consistent.
- Separate the supervised failure classifier from the unsupervised anomaly detector.
- Do not treat anomaly scores as failure probabilities.
- Prevent target leakage by excluding identifiers and failure-mode labels from the primary classifier inputs.
- Track the dataset version and model version associated with evaluation results.
- Do not expose the prototype as a safety-critical control system.

## Implementation order

1. Dataset acquisition and exploratory data analysis.
2. Reproducible preprocessing and baseline classifier.
3. Model comparison and evaluation.
4. Anomaly detection and SHAP explanations.
5. API and dashboard.
6. Tests, tracking, containerization, CI/CD, and monitoring.
