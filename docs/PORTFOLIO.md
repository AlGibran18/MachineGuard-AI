# Portfolio summary

Ready-to-use descriptions of MachineGuard AI. Every number comes from a report in this repository. Keep the synthetic-data statement when you reuse a result.

## One sentence

MachineGuard AI is an end-to-end predictive maintenance platform that classifies machine failure risk, flags unusual operating conditions, explains each prediction, and controls model releases from experiment to rollback.

## CV entry

**MachineGuard AI — Predictive Maintenance and MLOps Platform**
Python, XGBoost, scikit-learn, SHAP, MLflow, FastAPI, Streamlit, Docker Compose, Prometheus, Grafana, GitHub Actions

- Built an XGBoost failure classifier on the synthetic AI4I 2020 dataset that reached 0.8226 Average Precision and detected 44 of 51 recorded failures with 11 false alarms on 1,500 test observations.
- Raised cross-validated Average Precision from 0.7583 to 0.8706 with three physics-based features, then released the new model through a quality gate with a tested rollback.
- Served predictions, exact TreeSHAP explanations, and Isolation Forest anomaly scores through one FastAPI endpoint, with all 1,500 validation results matching the saved artifacts.
- Implemented a controlled model lifecycle with a quality gate, human approval, staging, canary traffic at 10%, 25%, and 50%, final promotion, and rollback.
- Published an online demo where visitors can analyze readings but cannot store data.
- Published signed container images with an SBOM and removed 28 of 81 High vulnerability findings by eliminating an unneeded system package.

## LinkedIn post

> I built MachineGuard AI, a predictive maintenance platform that covers the full path from a dataset to a monitored model release.
>
> It estimates failure risk with XGBoost, checks for unusual conditions with Isolation Forest, and explains every score with SHAP. FastAPI and Streamlit serve the results. MLflow, Docker, GitHub Actions, Prometheus, and Grafana support the release process.
>
> On 1,500 test observations, the model detected 44 of 51 recorded failures with 11 false alarms. The first version detected 37 with 14 false alarms. Three features based on machine physics made the difference. The dataset is synthetic, so these results show how the system performs on a benchmark and not in a real factory.
>
> The part I learned the most from was releasing models safely. A candidate has to pass a quality gate, independent evaluation, and human approval before it receives gradual traffic, and each step can be rolled back.
>
> Live demo: https://machineguard-algibran.streamlit.app
> Code and documentation: https://github.com/AlGibran18/MachineGuard-AI

## Interview notes

| Question | Short answer | Evidence |
| --- | --- | --- |
| Why Average Precision instead of accuracy? | Only 3.4% of the observations are failures. A model that never predicts a failure would be 96.6% accurate and useless. | [Evaluation protocol](PREPROCESSING.md#evaluation-protocol) |
| How was the threshold chosen? | On the validation split, with a budget of at most 20 false alarms. It stayed fixed for the test split. | [Model card](../reports/XGBOOST_MODEL_CARD.md) |
| How did you improve the model? | The inputs changed and the algorithm did not. Power, temperature difference, and torque-wear load follow the known failure physics of the dataset. They won all 25 cross-validation folds. | [Feature experiment](../reports/FEATURE_ENGINEERING.md) |
| Was the test split used twice? | Yes, once for each model version. The features and threshold were fixed before the second use, and the model card states it. | [Model card](../reports/XGBOOST_MODEL_CARD.md#final-test-results) |
| Why keep anomaly detection separate? | It has no failure labels and answers a different question. Only 2 of its 22 validation flags were recorded failures. | [Isolation Forest report](../reports/ISOLATION_FOREST_VALIDATION.md) |
| How do you know an explanation is correct? | The contributions must reconstruct the served score. The API withholds an explanation that does not. | [Explainability report](../reports/XGBOOST_EXPLAINABILITY.md) |
| How do you avoid training and serving skew? | Preprocessing and classifier are one artifact, and a check compares served results with the saved artifact. | [System audit](../reports/SYSTEM_AUDIT.md) |
| What happens when a canary model fails? | The gateway routes requests back to the Champion and stays there until an operator acts. | [Canary deployment](CANARY_DEPLOYMENT.md) |
| How does the batch route stay correct? | It scores all rows in one pass, and an audit requires all 1,500 validation results to equal the single responses exactly. | [Serving parity](../reports/SYSTEM_AUDIT.md) |
| How is the API protected? | Hashed keys with three roles, a rate limit, and a body size limit that also counts undeclared bodies. A missing key file stops the startup instead of opening the API. | [API security](API_SECURITY.md) |
| What would you improve first? | Evaluation on labeled field data, then user accounts and higher API throughput. | [Limitations](../README.md#limitations) |

## Claims to avoid

- Do not say that the same features would improve a model for real equipment. AI4I failures are generated by rules that use these quantities.
- Do not say that the model predicts when a machine will fail. It classifies one observation and does not estimate Remaining Useful Life.
- Do not present the results as factory performance or cost savings.
- Do not present the live machine view as real sensor data. The readings come from a simulator.
- Do not describe the demo as a production deployment. It runs on one host without redundancy or user accounts.
