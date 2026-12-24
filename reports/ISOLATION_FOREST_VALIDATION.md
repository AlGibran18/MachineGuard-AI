# Isolation Forest validation

Phase 6A measures how often operating conditions fall beyond a reference learned from AI4I training rows without recorded failures. It compares the resulting alerts with the fixed XGBoost failure alerts on the same 1,500 validation rows.

## Reproduce the experiment

Use the core Python 3.12 environment from the [development guide](../docs/DEVELOPMENT.md#set-up-the-environment). Run the following commands from the repository root.

```bash
python -m src.data.restore_ai4i
python -m src.evaluate_anomalies
```

The command prints the original CSV SHA-256, seed, fitted threshold, and validation counts as JSON. Use `--data PATH` for a verified copy of the same CSV in another location.

## Training and thresholds

- The shared 70/15/15 split uses seed `42`. The detector fits preprocessing and 200 trees on the 6,763 training rows with `Machine failure = 0`. The detector uses the six operating readings. XGBoost also calculates [three features](FEATURE_ENGINEERING.md#features) from them.
- The detector negates [scikit-learn's `score_samples`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html#sklearn.ensemble.IsolationForest.score_samples) so higher scores indicate more unusual observations. The alert threshold is the 99th percentile of the no-failure training scores, using NumPy's `higher` quantile method. Scores at or above **0.6250994933966336** trigger alerts.
- XGBoost is refitted on all 7,000 training rows and scored at the fixed **0.16947101056575775** threshold from the [supervised benchmark](XGBOOST_MODEL_CARD.md).

The experiment reports validation results. The reference percentile sets the threshold before validation scoring and does not set the validation alert rate.

## Validation alert overlap

| Recorded outcome | Rows | Both | Isolation Forest only | XGBoost only | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| Without recorded failure | 1,449 | 0 | 20 | 17 | 1,412 |
| With recorded failure | 51 | 2 | 0 | 43 | 6 |
| **Total** | **1,500** | **2** | **20** | **60** | **1,418** |

Isolation Forest flagged 22 observations (1.47%). Its two alerts on rows with recorded failures were also raised by XGBoost. The 20 additional alerts were on rows without recorded failures. AI4I supplies failure labels, which describe the outcome of the observation. It has no independent anomaly labels, so this comparison cannot establish whether those 20 observations are genuine operational anomalies.

The same detector is served by the API after its threshold and 22 validation flags are reproduced. [Detector artifact and anomaly endpoint](../docs/INFERENCE_API.md#anomaly-detector-artifact)
