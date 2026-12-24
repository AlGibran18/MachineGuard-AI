# AI4I tree model comparison

## Setup

This experiment compares Decision Tree and Random Forest with the [unweighted Logistic Regression reference](LOGISTIC_REGRESSION_CLASS_WEIGHTS.md). All models use the same six inputs, one-hot encoder, scaler, and 70/15/15 stratified split with seed `42`. Preprocessing is fitted separately within the same five stratified folds of the training partition. Each model is then fitted on all 7,000 training rows and scored on the 1,500 validation rows, which contain 51 recorded failures. The test partition remains reserved for final scoring under the [evaluation protocol](../docs/PREPROCESSING.md#evaluation-protocol).

| Model | Fixed configuration |
| --- | --- |
| Logistic Regression | Phase 3A configuration with uniform class weights |
| Decision Tree | `max_depth=4`, `min_samples_leaf=10`, `random_state=42` |
| Random Forest | `n_estimators=100`, `max_depth=8`, `min_samples_leaf=5`, `random_state=42` |

## Ranking performance

| Model | Mean training CV AP | Fold standard deviation | Validation AP | Validation ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4790 | 0.0839 | 0.3844 | 0.8622 |
| Decision Tree | 0.4065 | 0.0607 | 0.4509 | 0.9396 |
| Random Forest | 0.7182 | 0.0167 | 0.6796 | 0.9756 |

Random Forest had the highest Average Precision (AP) in each of the five training folds and on validation. Decision Tree had lower mean training CV AP than Logistic Regression and higher validation AP.

## Validation thresholds

Each model is evaluated at 0.50 and at the threshold that detects the most failures with at most 20 false alarms on validation. The budget rule breaks ties by choosing fewer false alarms and then the higher threshold. The figures below describe the validation data used to choose the budget thresholds. The JSON output contains the exact thresholds.

| Model and scenario | Threshold | Precision | Recall | Detected failures | Missed failures | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, reference | 0.5000 | 63.64% | 13.73% | 7 | 44 | 4 |
| Decision Tree, reference | 0.5000 | 75.00% | 17.65% | 9 | 42 | 3 |
| Random Forest, reference | 0.5000 | 76.47% | 25.49% | 13 | 38 | 4 |
| Logistic Regression, within budget | 0.2677 | 51.22% | 41.18% | 21 | 30 | 20 |
| Decision Tree, within budget | 0.7000 | 75.00% | 17.65% | 9 | 42 | 3 |
| Random Forest, within budget | 0.2490 | 64.81% | 68.63% | 35 | 16 | 19 |

Decision Tree assigns identical scores to observations in the same leaf, so lowering its threshold can add groups of alerts at once. Its two thresholds shown here produce the same predictions. Random Forest detected 14 more failures than Logistic Regression within the common budget and produced one fewer false alarm. Carry Random Forest forward as the candidate for the next model comparison on this synthetic benchmark.

## Reproduce

Use the [locked Python 3.12 environment](../docs/DEVELOPMENT.md#set-up-the-environment) and the [original AI4I CSV](../data/README.md). Run from the repository root.

```bash
python -m src.compare_tree_models
python -m pytest -q
```

The comparison command prints the CSV SHA-256, AP for each training fold, and validation metrics in JSON. The verified CSV SHA-256 was `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
