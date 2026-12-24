# AI4I Logistic Regression class-weight comparison

## Setup

The experiment compares `class_weight=None` with `class_weight="balanced"`. Both models use the same six inputs, preprocessing, solver, and stratified 70/15/15 split with seed `42`. Each pipeline is fitted independently inside the same five shuffled, stratified folds of the 7,000 training rows. The models are then fitted on all training rows and evaluated on the 1,500 validation rows, which contain 51 recorded failures. The test partition stays reserved for final scoring under the [evaluation protocol](../docs/PREPROCESSING.md#evaluation-protocol).

## Ranking performance

| Model | Mean training CV AP | Fold standard deviation | Validation AP | Validation ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Unweighted | 0.4790 | 0.0839 | 0.3844 | 0.8622 |
| Balanced | 0.4434 | 0.0655 | 0.3829 | 0.8750 |

The unweighted model had higher Average Precision (AP) in four of five training folds. Validation AP was close, with a difference of about 0.0015. The balanced model had higher validation ROC-AUC.

## Validation thresholds

The reference threshold is 0.50. The second scenario uses a budget of at most 20 false alarms, anchored to the [max-F1 threshold analysis](LOGISTIC_REGRESSION_THRESHOLDS.md). For each model, the sweep selects the threshold that detects the most failures within the budget. Ties favor fewer false alarms and then the higher threshold. Selections and counts in this table are based on validation. The exact thresholds are in the JSON output.

| Model and scenario | Threshold | Precision | Recall | Detected failures | Missed failures | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted, reference | 0.5000 | 63.64% | 13.73% | 7 | 44 | 4 |
| Balanced, reference | 0.5000 | 13.65% | 72.55% | 37 | 14 | 234 |
| Unweighted, within budget | 0.2677 | 51.22% | 41.18% | 21 | 30 | 20 |
| Balanced, within budget | 0.9148 | 52.78% | 37.25% | 19 | 32 | 17 |

Keep the unweighted Logistic Regression as the reference for the next model comparison. It had higher mean training CV AP and detected two more failures under the common validation budget. The balanced model used three fewer false alarms in that scenario. At 0.50, its higher recall came with 234 false alarms. This is a comparison on a synthetic benchmark.

## Reproduce

Use the [locked Python 3.12 environment](../docs/DEVELOPMENT.md#set-up-the-environment) and the [original AI4I CSV](../data/README.md). Run from the repository root.

```bash
python -m src.compare_class_weights
python -m pytest -q
```

The command prints the CSV SHA-256, per-fold AP, and validation counts as JSON. The verified input SHA-256 was `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
