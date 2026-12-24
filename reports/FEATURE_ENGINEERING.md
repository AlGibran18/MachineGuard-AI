# Physical features for the AI4I classifier

This experiment tests whether three physical quantities improve the fixed XGBoost classifier. They do. With the same limit of 14 false alarms on validation, the candidate detects 43 of 51 recorded failures and the version 1.0 model detects 38.

The candidate is now the served model. The experiment itself never scores the test split. The [model card](XGBOOST_MODEL_CARD.md#final-test-results) reports the test result.

## Features

Each feature is computed from the six existing inputs of one observation. The API input stays the same.

| Feature | Formula |
| --- | --- |
| Mechanical power (W) | Torque × rotational speed × 2π / 60 |
| Temperature difference (K) | Process temperature − air temperature |
| Torque-wear load (min Nm) | Torque × tool wear |

**These features follow published knowledge about the data.** UCI documents the [rules that generate the synthetic failures](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), and three of the rules use these quantities. The gain shows the value of domain knowledge on this benchmark. It does not show that the same features would help on another machine.

## Setup

Every variant uses the version 1.0 XGBoost configuration, the original 7,000 training rows, and the original 1,500 validation rows. Only the inputs change. Average Precision (AP) is measured with five-fold cross-validation repeated five times on the training rows. The variant is selected by its mean AP in this cross-validation. The threshold then maximizes detected validation failures with at most 20 false alarms.

## Results

| Inputs | Training CV AP | Fold standard deviation | Folds above raw (of 25) | Validation AP | Detected (of 51) | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw inputs, version 1.0 | 0.7583 | 0.0603 | | 0.7602 | 38 | 14 |
| Raw and power | 0.8071 | 0.0539 | 24 | 0.7713 | 43 | 16 |
| Raw and temperature difference | 0.8242 | 0.0472 | 25 | 0.8784 | 44 | 18 |
| Raw and torque-wear load | 0.7902 | 0.0537 | 21 | 0.7813 | 41 | 19 |
| **Raw and all three** | **0.8706** | **0.0434** | **25** | **0.8442** | **45** | **17** |

The temperature difference alone has a higher validation AP than all three features. The selection still follows cross-validation, because validation has only 51 failures and one split can favor a variant by chance. Repeated folds share training rows, so 25 wins are not 25 independent confirmations.

The next table uses the same false alarm limit for both models on validation.

| False alarm limit | Version 1.0 detected | Candidate detected |
| ---: | ---: | ---: |
| 5 | 33 | 41 |
| 10 | 35 | 41 |
| 14 | 38 | 43 |
| 20 | 38 | 45 |

## Which failures are still missed

The counts below use out-of-fold training predictions at each model's validation threshold. One failure can have several modes.

| Recorded mode | Failures | Version 1.0 detected | Candidate detected | Documented rules detected |
| --- | ---: | ---: | ---: | ---: |
| Heat dissipation (HDF) | 73 | 65 | 72 | 73 |
| Power (PWF) | 72 | 61 | 71 | 72 |
| Overstrain (OSF) | 71 | 56 | 68 | 71 |
| Tool wear (TWF) | 33 | 4 | 3 | 2 |
| No listed mode | 7 | 0 | 0 | 0 |
| **All failures** | **237** | **167** | **195** | **199** |
| False alarms (of 6,763) | | 69 | 59 | 0 |

The candidate finds almost every failure that follows a deterministic rule. Tool wear failures happen at a randomly chosen wear time, so the readings contain little information about them. Failures without a listed mode have no documented cause. More model tuning is unlikely to detect these two groups.

The published rules are a stronger detector than the model on this dataset. On validation, they detect 44 failures without a false alarm. A real machine has no published rule list, so the model remains the object of this project. The comparison shows how close it comes to the limit of the data.

## Calibration

| Model | Validation Brier score | Out-of-fold Brier score |
| --- | ---: | ---: |
| Version 1.0 | 0.0149 | 0.0153 |
| Candidate | 0.0099 | 0.0096 |

A lower Brier score means that scores are closer to the observed outcomes. A separate check with Platt scaling and isotonic regression changed the candidate's validation score by less than 0.0002. The candidate therefore needs no calibration step, which keeps its explanations exact.

## Adoption and limits

- The candidate passed the [promotion gate](../docs/MODEL_REGISTRY.md) against a version 1.0 champion in an isolated registry. It has a higher validation AP, more detected failures, and 17 false alarms against the budget of 20. A rollback restored the version 1.0 model, its threshold, and its explanations. A second promotion also succeeded.
- Validation has now been used for several model comparisons, so its results are optimistic.
- The test split was already scored for version 1.0, so the candidate's test result is a second use of that split.
- The data is synthetic. The result does not describe real equipment.

## Reproduce

Use the [locked Python 3.12 environment](../docs/DEVELOPMENT.md#set-up-the-environment) and the [original AI4I CSV](../data/README.md).

```bash
python -m src.compare_features
```
