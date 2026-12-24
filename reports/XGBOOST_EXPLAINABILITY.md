# XGBoost explainability on AI4I

This report uses TreeSHAP to explain the verified XGBoost artifact on the original 1,500 validation observations. It uses the frozen alert threshold of `0.16947101056575775` from the [XGBoost model card](XGBOOST_MODEL_CARD.md).

## Reproduce the report

Set up the locked Python 3.12 and MLflow environment. Use a run that finished with `model.verification=passed`, or record a fresh run to obtain its ID. [MLflow setup and verification](../docs/EXPERIMENT_TRACKING.md)

```bash
python -m src.data.restore_ai4i
python -m src.track_experiment
python -m src.explain_predictions --run-id RUN_ID
```

The command rechecks the run's manifest, model files, and prediction parity before explaining the saved pipeline. It writes `summary.json`, `shap_importance.png`, and `shap_examples.png` under `mlruns/explanations/RUN_ID/` by default. Use `--output PATH` for a different destination or `--store PATH` and `--data PATH` for an alternate MLflow store or verified CSV. The JSON includes the run ID, manifest and dataset digests, source commit, split seed, fitted feature names, and reconstruction errors.

## Method and verification

The command uses exact TreeSHAP from the locked XGBoost runtime. Feature names come from the fitted preprocessing step in model input order, which yields three one-hot product type indicators, five numeric readings, and three [calculated features](FEATURE_ENGINEERING.md#features). The signed contributions are measured in failure log-odds. The base margin plus all eleven contributions reconstructs the raw model margin for each row. [XGBoost contribution API](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict)

All 1,500 rows passed the raw margin check with `rtol=1e-6` and `atol=2e-5`. The largest absolute difference was **3.74 × 10⁻⁶ log-odds**. Converting the native margins to probabilities reproduced the verified failure scores with a maximum absolute difference of **0.0** in the reference run.

## Global feature contributions

![Mean absolute SHAP values for all eleven fitted features](shap_importance.png)

Tool wear (**0.884** log-odds), rotational speed (**0.702**), and temperature difference (**0.597**) had the largest mean absolute contributions. Mechanical power followed at **0.494**. In the version 1.0 model, air temperature reached 0.650. It now contributes 0.118, because the temperature difference describes heat dissipation more directly. This ranking measures how strongly the fitted model used each feature across validation. The calculated features share information with the readings they come from, so TreeSHAP can divide one effect between them. The interpretation is limited to model behavior on the synthetic AI4I benchmark.

## Individual predictions

Each example is the validation observation closest to the frozen threshold in its outcome group. The smaller original row index breaks ties. A probability at or above the threshold raises an alert. Row indices are zero-based positions in the benchmark CSV.

| Outcome | Row index | Failure probability | Main contributions |
| --- | ---: | ---: | --- |
| Detected failure | 4034 | 0.169471 | High tool wear increased the score. Torque and mechanical power partly offset it. The probability equaled the alert threshold. |
| Alert without recorded failure | 4375 | 0.190817 | Tool wear and a small temperature difference increased the score. Rotational speed reduced it. |
| Missed failure | 9015 | 0.082585 | High tool wear increased the score. Mechanical power and temperature difference pushed it down, and the probability stayed below threshold. |

![Signed SHAP contributions for a detected failure, an alert without a recorded failure, and a missed failure](shap_examples.png)

The API returns the same exact TreeSHAP calculation for individual requests. [Explanation response](../docs/INFERENCE_API.md#read-the-explanation)
