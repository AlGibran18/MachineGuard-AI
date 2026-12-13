# MachineGuard AI XGBoost model card

## Model and intended use

MachineGuard classifies whether six operating-condition readings are associated with an observation labeled `Machine failure` in the synthetic AI4I 2020 benchmark. Its intended use is a portfolio demonstration of maintenance decision support. Operational deployment would require evaluation with labeled field data.

| Item | Value |
| --- | --- |
| Model | CPU XGBoost 3.4.1 with a fixed 150-tree histogram configuration, depth 3, learning rate 0.05, and seed 42 |
| Training input | `Type` and five operating readings from the [data dictionary](../docs/DATA_DICTIONARY.md) |
| Preprocessing | One-hot encoding and standardization fitted with the classifier on the training partition |
| Target | Original binary `Machine failure` label |
| Source data | Original AI4I 2020 UCI CSV, 10,000 synthetic observations |
| CSV SHA-256 | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |
| Split | Stratified 70/15/15, seed 42 |
| Decision rule | Predict failure for scores greater than or equal to `0.2691360414028168` |

The [Phase 3E comparison](XGBOOST_COMPARISON.md#candidate-for-final-scoring) selected the model and threshold on validation. Final scoring reused the same configuration and the original 7,000 training rows. That preserves the fitted model and threshold combination established during validation.

## Final test results

The test partition contains 1,500 observations, including 51 recorded failures. AP and ROC-AUC use the model scores. The other results use the validation-selected threshold.

| Metric | Test result |
| --- | ---: |
| Average Precision | 0.7510 |
| ROC-AUC | 0.9635 |
| Precision | 72.55% |
| Recall | 72.55% |
| F1 | 0.7255 |

| Observed label | Predicted nonfailure | Predicted failure |
| --- | ---: | ---: |
| Nonfailure | 1,435 | 14 |
| Failure | 14 | 37 |

The fixed threshold detected 37 of the 51 recorded failures, missed 14, and produced 14 false alarms. The validation budget of 20 false alarms guided threshold selection. The test counts report what happened under that fixed rule.

## Evaluation limits

- The benchmark represents a recorded label for an observation. Forecasting a failure horizon or remaining useful life requires a different target and evaluation design.
- Historical EDA included aggregate information from the full CSV, including rows later assigned to the test partition. The model fit used training only, and the threshold came from validation. Interpret these test results alongside the [evaluation protocol](../docs/PREPROCESSING.md#evaluation-protocol).
- The test partition has 51 positive observations, so a single changed detection moves recall by about two percentage points. Score calibration, performance across facilities, and operational alarm costs require further validation.
- The model is designed for a synthetic benchmark demo. Physical inspections and equipment safety controls remain the responsibility of qualified personnel and established procedures.

## Reproduce

Use the [original CSV](../data/README.md) and the [locked Python environment](../README.md#getting-started). Run from the repository root.

```bash
python -m src.evaluate_final
python -m pytest -q
```

The evaluation command requires the benchmark SHA-256 and prints the test metrics as JSON. The recorded run used Python 3.12.14, pandas 3.0.1, scikit-learn 1.10.0, and XGBoost 3.4.1.
