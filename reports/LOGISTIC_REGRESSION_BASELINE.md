# AI4I 2020 logistic regression baseline

## Setup

This experiment compares two classifiers on the original AI4I 2020 synthetic benchmark. Both models use the recorded `Machine failure` target and the [Phase 2 split](../docs/PREPROCESSING.md). They fit on 7,000 training observations (237 recorded failures) and are evaluated on 1,500 validation observations (51 recorded failures). The 1,500-row test partition is reserved for final scoring. The [evaluation protocol](../docs/PREPROCESSING.md#evaluation-protocol) records its earlier aggregate exposure during EDA.

| Model | Configuration |
| --- | --- |
| DummyClassifier | `strategy="prior"`, so every observation receives the training failure proportion. |
| Logistic Regression | One-hot encoding and scaling inside one scikit-learn pipeline. Uses the `lbfgs` solver, default regularization, up to 1,000 iterations, and uniform class weights. |

Both models use the stratified 70/15/15 split with seed `42`. Average Precision (AP) is the primary metric because failures make up 3.40% of validation observations. AP and ROC-AUC use predicted probabilities. The remaining metrics classify probabilities of 0.50 or higher as failures. Precision, recall, and F1 are reported as zero when the corresponding score is undefined.

## Validation results

| Model | AP | ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier | 0.0340 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.3844 | 0.8622 | 0.6364 | 0.1373 | 0.2258 |

| Model | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: |
| DummyClassifier | 1,449 | 0 | 51 | 0 |
| Logistic Regression | 1,445 | 4 | 44 | 7 |

Logistic Regression ranks recorded failures higher than the dummy baseline, with AP of 0.3844 versus 0.0340. At the initial threshold, it identifies 7 of 51 recorded failures and raises 4 false alarms. Missing 44 failures makes the precision–recall trade-off important when comparing thresholds in a later validation experiment. These scores describe the synthetic benchmark.

## Reproduce

Place the [original CSV](../data/README.md) at `data/raw/ai4i2020.csv`, install the project requirements, and run from the repository root.

```bash
python -m src.train_baseline
python -m pytest -q
```

Use `--data` to read the CSV from another path. The command validates the CSV and prints the validation results and file SHA-256 as JSON. This run used Python 3.12.14, pandas 3.0.1, and scikit-learn 1.10.0. The CSV SHA-256 was `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
