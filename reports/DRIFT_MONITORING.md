# AI4I batch drift monitoring

Phase 9B measures changes in the six input distributions and the XGBoost failure-score distribution. A simulated **+10 Nm** torque offset increased validation alerts from **62 of 1,500** observations (4.13%) to **264 of 1,500** (17.60%) at the same model threshold.

## Reference and simulation

The command verifies the original AI4I CSV hash and reconstructs the stratified splits using the seed in the MLflow run. It loads the saved XGBoost pipeline, verifies the artifact hashes, and confirms validation score and alert parity. It uses the 7,000 training rows as the reference and the 1,500 original validation rows as the comparison window. A copy of those validation rows receives a fixed +10 Nm torque offset on every row, preserving row order and all other inputs. All three windows use the same fitted pipeline. The final test partition stays reserved for the [benchmark evaluation](XGBOOST_MODEL_CARD.md#final-test-results).

Numeric features and failure scores use the first Wasserstein distance, which measures the distance between empirical distributions in the original measurement units. Compare distances for the same feature across windows. Product type uses total variation, half the sum of the absolute differences in category proportions across all categories, on a scale from zero to one. [SciPy Wasserstein distance reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html)

## Feature and score distances

| Distribution | Unit | Training to original | Training to shifted | Original to shifted |
| --- | --- | ---: | ---: | ---: |
| Product type | Proportion | 0.0038 | 0.0038 | 0.0000 |
| Air temperature | K | 0.0521 | 0.0521 | 0.0000 |
| Process temperature | K | 0.0504 | 0.0504 | 0.0000 |
| Rotational speed | rpm | 6.7639 | 6.7639 | 0.0000 |
| Torque | Nm | 0.5168 | 9.5008 | 10.0000 |
| Tool wear | min | 1.7585 | 1.7585 | 0.0000 |
| XGBoost failure score | Probability | 0.0022 | 0.0984 | 0.0978 |

The paired comparison isolates the simulated input offset. Torque moved by 10 Nm and the other five feature distances were zero. At the frozen threshold of `0.16947101056575775`, the score and alert summaries were as follows.

| Window | Rows | Mean failure score | Alerts |
| --- | ---: | ---: | ---: |
| Training reference | 7,000 | 3.37% | 259 (3.70%) |
| Original validation | 1,500 | 3.43% | 62 (4.13%) |
| Shifted validation | 1,500 | 13.21% | 264 (17.60%) |

![Empirical cumulative distributions for torque and failure scores across the three windows](drift_distributions.png)

These results describe model behavior on a synthetic benchmark with a simulated input offset. Evaluating real-world failure rates or model performance under drift requires labeled observations from the affected operating conditions.

## Reproduce the report

Follow the [MLflow setup](../docs/EXPERIMENT_TRACKING.md#record-a-run) to restore the benchmark CSV and install the locked Python 3.12 dependencies. Use the run ID printed by `track_experiment`, or reuse a finished run with model verification marked as passed.

```bash
python -m src.track_experiment
python -m src.monitor_drift --run-id RUN_ID
```

The drift command prints aggregate JSON and writes `summary.json` and `drift_distributions.png` under `mlruns/drift/RUN_ID/`. Use `--store PATH` and `--data PATH` for a different store or CSV location, and `--output PATH` to choose a different output directory.

The JSON records the MLflow run ID, model manifest digest, source commit, CSV SHA-256, split seed, window sizes, and full-precision results. This report used run `703bd158093347a480be9fba2ad31d52` with split seed `42` and dataset SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
