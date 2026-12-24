# AI4I XGBoost comparison

## Setup

This experiment compares one fixed XGBoost configuration with the [Random Forest reference](TREE_MODEL_COMPARISON.md). Both pipelines use the same six features, preprocessing, and five stratified training folds with seed `42`. They are then fitted on all 7,000 training rows and scored on the same 1,500 validation rows, which contain 51 recorded failures. The test partition was reserved for the separate [final evaluation](XGBOOST_MODEL_CARD.md).

| Model | Configuration |
| --- | --- |
| Random Forest | 100 trees, maximum depth 8, minimum leaf size 5, seed 42 |
| XGBoost | 150 trees, maximum depth 3, learning rate 0.05, minimum child weight 1, full row and feature sampling, uniform class weights, CPU histogram training with one thread, seed 42 |

## Ranking performance

| Model | Mean training CV AP | Fold standard deviation | Validation AP | Validation ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.7182 | 0.0167 | 0.6796 | 0.9756 |
| XGBoost | 0.7450 | 0.0520 | 0.7602 | 0.9772 |

XGBoost had higher Average Precision (AP) in four of five training folds and on validation. Random Forest had lower AP variation across the five folds.

## Validation thresholds

The budget threshold maximizes recorded failures detected with at most 20 false alarms on validation. Ties favor fewer false alarms and then a higher threshold. These counts describe the same validation observations used to select each threshold. The command prints exact thresholds in JSON.

| Model and scenario | Threshold | Precision | Recall | Detected failures | Missed failures | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest, reference | 0.5000 | 76.47% | 25.49% | 13 | 38 | 4 |
| XGBoost, reference | 0.5000 | 87.10% | 52.94% | 27 | 24 | 4 |
| Random Forest, within budget | 0.2490 | 64.81% | 68.63% | 35 | 16 | 19 |
| XGBoost, within budget | 0.2691 | 73.08% | 74.51% | 38 | 13 | 14 |

## Candidate for final scoring

The selected candidate was the fixed XGBoost pipeline with the validation-selected threshold **`0.2691360414028168`**. It had higher mean training CV AP and detected three additional recorded failures with five fewer false alarms under the common validation budget. This pipeline became the version 1.0 model. The current model keeps its configuration and adds [calculated features](FEATURE_ENGINEERING.md). The [model card](XGBOOST_MODEL_CARD.md#final-test-results) records the final test evaluation of both. The 20-alarm budget defines the validation comparison on this synthetic benchmark.

## Reproduce

Use the [locked Python 3.12 environment](../docs/DEVELOPMENT.md#set-up-the-environment) and the [original AI4I CSV](../data/README.md). Run from the repository root.

```bash
python -m src.compare_boosting
python -m pytest -q
```

The command prints the exact dataset SHA-256, per-fold AP, and validation metrics. The run used Python 3.12.14, scikit-learn 1.10.0, and XGBoost 3.4.1. The verified CSV SHA-256 was `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
