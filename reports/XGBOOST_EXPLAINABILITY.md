# XGBoost explainability on AI4I

Phase 6B uses TreeSHAP to explain the verified XGBoost artifact on the original 1,500 validation observations. It uses the frozen alert threshold of `0.2691360414028168` from the [XGBoost model card](XGBOOST_MODEL_CARD.md).

## Reproduce the report

Set up the locked Python 3.12 and MLflow environment. Use a run that finished with `model.verification=passed`, or record a fresh run to obtain its ID. [MLflow setup and verification](../docs/EXPERIMENT_TRACKING.md)

```bash
python -m src.data.restore_ai4i
python -m src.track_experiment
python -m src.explain_predictions --run-id RUN_ID
```

The command rechecks the run's manifest, model files, and prediction parity before explaining the saved pipeline. It writes `summary.json`, `shap_importance.png`, and `shap_examples.png` under `mlruns/explanations/RUN_ID/` by default. Use `--output PATH` for a different destination or `--store PATH` and `--data PATH` for an alternate MLflow store or verified CSV. The JSON includes the run ID, manifest and dataset digests, source commit, split seed, fitted feature names, and reconstruction errors.

## Method and verification

The command uses exact TreeSHAP from the locked XGBoost runtime. Feature names come from the fitted preprocessing step in model input order, which yields five numeric features and the three one-hot product type indicators. The signed contributions are measured in failure log-odds. The base margin plus all eight contributions reconstructs the raw model margin for each row. [XGBoost contribution API](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict)

All 1,500 rows passed the raw margin check with `rtol=1e-6` and `atol=2e-5`. The largest absolute difference was **5.70 × 10⁻⁶ log-odds**. Converting the native margins to probabilities reproduced the verified failure scores with a maximum absolute difference of **0.0** in the reference run.

## Global feature contributions

![Mean absolute SHAP values for all eight fitted features](shap_importance.png)

Torque (**1.061** log-odds), tool wear (**0.922**), and rotational speed (**0.655**) had the largest mean absolute contributions. Air temperature was close behind at **0.650**. This ranking measures how strongly the fitted model used each feature across validation. Its interpretation is limited to model behavior on the synthetic AI4I benchmark.

## Individual predictions

Each example is the validation observation closest to the frozen threshold in its outcome group. The smaller original row index breaks ties. A probability at or above the threshold raises an alert. Row indices are zero-based positions in the benchmark CSV.

| Outcome | Row index | Failure probability | Main contributions |
| --- | ---: | ---: | --- |
| Detected failure | 4720 | 0.269136 | Air temperature and rotational speed increased the score. Torque partly offset them. The probability equaled the alert threshold. |
| Alert without recorded failure | 4216 | 0.277354 | Rotational speed and air temperature were the largest positive contributions. Tool wear reduced the score. |
| Missed failure | 4600 | 0.188755 | Air temperature and rotational speed increased the score. Torque and tool wear pushed it down, and the probability stayed below threshold. |

![Signed SHAP contributions for a detected failure, an alert without a recorded failure, and a missed failure](shap_examples.png)

The API returns the same exact TreeSHAP calculation for individual requests. [Explanation response](../docs/INFERENCE_API.md#read-the-explanation)
