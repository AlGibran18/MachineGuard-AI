# MachineGuard AI

**An end-to-end predictive maintenance prototype using Machine Learning, Anomaly Detection, Explainable AI, and MLOps.**

> **Project status:** Early development — project foundation and dataset selection.

MachineGuard AI aims to help maintenance teams identify machine operating conditions associated with a higher risk of failure. The project will combine a supervised failure-risk model, anomaly detection, model explanations, and a reproducible deployment workflow.

The first version uses the **AI4I 2020 Predictive Maintenance Dataset**, a synthetic industrial benchmark. Results from this dataset are useful for demonstrating an ML workflow, but they must not be presented as validated performance on real factory equipment.

## Project goals

- Estimate the probability of a machine failure from operating-condition measurements.
- Flag unusual operating patterns with an anomaly-detection model.
- Explain model predictions using Explainable AI (SHAP).
- Serve predictions through an API and an interactive dashboard.
- Build a reproducible ML workflow with experiment tracking, data versioning, tests, and CI/CD.

## Version 1 scope

- Primary task: binary classification of `Machine failure`.
- Secondary exploration: anomaly detection with Isolation Forest.
- Explainability: SHAP explanations for model predictions.
- Interface: FastAPI backend and Streamlit dashboard.
- MLOps: MLflow, DVC, Docker, and GitHub Actions as the project matures.

**Important scope note:** AI4I 2020 does not provide a Remaining Useful Life (RUL) target or a full run-to-failure trajectory. Therefore, Version 1 focuses on failure-risk classification, not RUL prediction. A separate time-series dataset such as NASA C-MAPSS may be considered for a later RUL extension.

## Planned technology stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost |
| Anomaly detection | Isolation Forest |
| Explainable AI | SHAP |
| Experiment tracking | MLflow |
| Data versioning | DVC |
| API | FastAPI |
| Dashboard | Streamlit |
| Storage | PostgreSQL (if required by the application) |
| Packaging and deployment | Docker |
| Automation | GitHub Actions |
| Data/model monitoring | Evidently |

Tools will be introduced incrementally; the initial milestone is data understanding and a reliable baseline.

## Repository structure

```text
MachineGuard-AI/
├── data/
│   ├── raw/                 # Original dataset (kept out of Git)
│   ├── processed/           # Cleaned/transformed data (kept out of Git)
│   └── README.md            # Dataset source and handling instructions
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATA_DICTIONARY.md
│   └── PROJECT_CHARTER.md
├── notebooks/               # Exploratory analysis
├── src/                     # Reusable application and ML code
├── tests/                   # Automated tests
├── reports/                 # Generated analysis and evaluation reports
├── .gitignore
├── LICENSE
└── README.md
```

## Getting started

Use Python 3.12. The dev container selects that runtime and installs the locked dependencies in `requirements.txt`. In a local Python 3.12 environment, run `python -m pip install -r requirements.txt`. Run `python -m pytest -q` to reproduce the checks that GitHub Actions runs on pull requests.

Update direct dependencies in `requirements.in` and regenerate the lock with `uv pip compile --universal --python-version 3.12 requirements.in --output-file requirements.txt`.

1. Read [the project charter](docs/PROJECT_CHARTER.md).
2. Review the [dataset documentation](docs/DATA_DICTIONARY.md).
3. Follow [the dataset acquisition instructions](data/README.md).
4. Run the [data understanding notebook](notebooks/01_data_understanding.ipynb) in the project Python environment.
5. Review the [planned architecture](docs/ARCHITECTURE.md).
6. Follow the [preprocessing guide](docs/PREPROCESSING.md) to verify the stratified split and feature transformations.
7. Run and review the [Logistic Regression baseline](reports/LOGISTIC_REGRESSION_BASELINE.md).
8. Compare validation results in the [decision threshold analysis](reports/LOGISTIC_REGRESSION_THRESHOLDS.md).
9. Review the [Logistic Regression class-weight comparison](reports/LOGISTIC_REGRESSION_CLASS_WEIGHTS.md).
10. Review the [Decision Tree and Random Forest comparison](reports/TREE_MODEL_COMPARISON.md).

## Dataset and attribution

Dataset: [AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset is distributed under **CC BY 4.0**. See [data/README.md](data/README.md) for attribution and handling details.

## Development roadmap

1. Project foundation and GitHub repository setup.
2. Dataset acquisition, documentation, and exploratory data analysis.
3. Data preprocessing and feature engineering.
4. Supervised model development and evaluation.
5. Anomaly detection and Explainable AI.
6. FastAPI service and Streamlit dashboard.
7. MLOps, testing, containerization, and deployment.
8. Monitoring, documentation, and final validation.

## License

The source code in this repository is released under the MIT License. The dataset has its own license; see the UCI dataset page and [data/README.md](data/README.md).
