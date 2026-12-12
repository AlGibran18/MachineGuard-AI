# AI4I 2020 decision threshold analysis

This experiment uses the same Logistic Regression pipeline, unweighted training configuration, and seed `42` as the [baseline](LOGISTIC_REGRESSION_BASELINE.md). The pipeline fits on 7,000 training observations. Thresholds are evaluated on 1,500 validation observations with 51 recorded failures. The test partition is reserved for final scoring. The [evaluation protocol](../docs/PREPROCESSING.md#evaluation-protocol) records its earlier aggregate exposure during EDA.

## Threshold selection

A score greater than or equal to the threshold is classified as a failure. The reference threshold is 0.50. The sweep considers each distinct validation probability. For the max-F1 option, ties favor higher precision and then the higher threshold. At each recall target, selection favors the highest precision among eligible thresholds, breaking ties by higher recall and then the higher threshold. The recall targets are experimental comparison points.

## Validation results

| Selection | Threshold | Precision | Recall | F1 | Detected failures | Missed failures | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0.5000 | 63.64% | 13.73% | 0.2258 | 7 | 44 | 4 |
| Max F1 | 0.2677 | 51.22% | 41.18% | 0.4565 | 21 | 30 | 20 |
| Recall ≥ 50% | 0.1106 | 27.08% | 50.98% | 0.3537 | 26 | 25 | 70 |
| Recall ≥ 70% | 0.0301 | 12.59% | 70.59% | 0.2136 | 36 | 15 | 250 |

The thresholds are rounded for display. Use the full values from the script output to reproduce the classifications. All options use the same probabilities and have the same Average Precision (0.3844) and ROC-AUC (0.8622).

![Validation precision–recall curve and detected failures, missed failures, and false alarms at the selected thresholds](logistic_thresholds.png)

The max-F1 option detects 14 more failures than the reference and raises 16 additional false alarms. Moving from max F1 to the recall ≥ 70% option detects another 15 failures and raises another 230 false alarms. These counts describe the validation split of a synthetic benchmark. They can serve as reference points when comparing class weighting or a different model.

## Reproduce

Place the [original CSV](../data/README.md) at `data/raw/ai4i2020.csv`, install the project requirements, and run from the repository root.

```bash
python -m src.analyze_thresholds --plot reports/logistic_thresholds.png
python -m pytest -q
```

The command validates the CSV and prints its SHA-256, selected thresholds, and validation metrics as JSON. This run used Python 3.12.14, pandas 3.0.1, scikit-learn 1.10.0, and Matplotlib 3.11.2. The CSV SHA-256 was `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
