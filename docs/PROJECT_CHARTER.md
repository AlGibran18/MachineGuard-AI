# MachineGuard AI — Project Charter

This charter records the original scope and goals. Version 1.0 delivers the objectives below. See the [architecture](ARCHITECTURE.md) and the [changelog](../CHANGELOG.md) for the implemented system.

## 1. Project summary

MachineGuard AI is an end-to-end predictive maintenance prototype. It will use machine operating-condition data to estimate failure risk, identify unusual operating patterns, and explain model outputs. The project will also demonstrate reproducible machine-learning practices and a deployable application interface.

## 2. Problem statement

Unexpected equipment failures can interrupt operations, increase maintenance costs, and create avoidable downtime. Maintenance teams can benefit from analytical tools that help prioritize inspection using available operating-condition measurements.

MachineGuard AI is intended as a decision-support prototype. It does not replace qualified maintenance personnel, physical inspections, or industrial safety systems.

## 3. Objectives

1. Build a supervised model that estimates whether a machine observation is associated with a failure.
2. Explore anomaly detection to flag operating patterns that differ from normal observations.
3. Provide explanations for supervised model predictions using SHAP.
4. Expose model outputs through a FastAPI service and a Streamlit dashboard.
5. Make the workflow reproducible through data/model versioning, experiment tracking, automated tests, and CI/CD.

## 4. Version 1 scope

- Use the AI4I 2020 Predictive Maintenance Dataset as the initial benchmark.
- Treat `Machine failure` as the primary binary classification target.
- Start with transparent baselines before evaluating more complex models such as XGBoost.
- Evaluate class-sensitive metrics, including precision, recall, F1-score, PR-AUC, and the confusion matrix. Accuracy alone is not sufficient.
- Explore Isolation Forest as a separate anomaly-detection component.
- Use SHAP to explain the supervised model.
- Develop an API and dashboard after the data and model pipeline is stable.

## 5. Out of scope for Version 1

- Direct control of industrial machinery.
- Production deployment in a real factory.
- Live sensor streaming or integration with industrial control systems.
- Remaining Useful Life (RUL) estimation from the AI4I 2020 dataset.

The AI4I 2020 dataset is a synthetic tabular benchmark and does not provide an explicit RUL target or a complete run-to-failure sequence. RUL can be considered as a separate future extension using a suitable time-series dataset, for example NASA C-MAPSS.

## 6. Initial dataset

**AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

- 10,000 observations.
- 14 columns in the original dataset.
- Synthetic data representing industrial machine operation.
- Six candidate input variables after excluding identifiers: product type and five operating-condition measurements.
- Primary target: `Machine failure`.
- Five additional failure-mode labels: `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`.

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) and [../data/README.md](../data/README.md).

## 7. Evaluation principles

- Prevent data leakage: identifiers and target-derived failure-mode labels must not be used as inputs when predicting `Machine failure`.
- Use a stratified train/validation/test strategy where appropriate.
- Fit preprocessing steps only on training data.
- Report class distribution and class-sensitive metrics.
- Record model parameters, data version, and evaluation results.
- Clearly state that benchmark results on synthetic data do not establish real-world industrial reliability.

## 8. Initial success criteria

The first complete milestone is achieved when:

- The original dataset can be obtained and its source/license are documented.
- Data validation and exploratory analysis are reproducible.
- A baseline classifier is trained and evaluated without target leakage.
- Evaluation includes appropriate class-sensitive metrics.
- The repository explains the problem, scope, dataset, and planned architecture.

Further acceptance criteria will be defined for the API, dashboard, and MLOps milestones.

## 9. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data may not represent a real factory | State the limitation clearly and avoid real-world performance claims. |
| Failure labels may be imbalanced | Report precision, recall, F1, PR-AUC, and confusion matrix. |
| Target leakage from failure-mode columns | Exclude target columns from the input feature set. |
| Model may overfit the benchmark | Use held-out evaluation and cross-validation where appropriate. |
| Too many tools introduced too early | Build and validate the data/model baseline before adding deployment and MLOps components. |

## 10. Dataset reference

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
