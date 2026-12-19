# Champion-challenger evaluation and shadow testing

The shadow evaluator compares the current verified AI4I registry champion with a specific source-qualified feedback candidate. It replays independent labeled observations, runs the champion first for each observation, and then records the challenger result. This is an isolated, offline shadow simulation. Serving continues through the existing API, model selection, and deployment configuration.

## Prepare an independent evaluation cohort

Train and register the feedback candidate using the [feedback training guide](FEEDBACK_TRAINING.md). Keep its original snapshot available. For observed feedback, collect and independently review new labeled observations. Export the cohort from the prediction store using the training snapshot as an exclusion filter.

```bash
python -m src.export_feedback --source observed --output feedback/shadow-observed.csv \
  --exclude-snapshot-id TRAINING_SNAPSHOT_SHA256
python -m src.version_feedback --feedback feedback/shadow-observed.csv --expected-sha256 EXPORT_SHA256
```

Use the actual training snapshot ID and the checksum returned by the export command. The export excludes any record whose prediction ID or exact predictor group already exists in the training snapshot. It reports the number of excluded rows. The snapshot validator also checks source consistency, minimum distinct observations and class coverage, conflicting labels, and overlap with AI4I. The evaluator enforces cross-snapshot independence again even for externally prepared exports. It uses all unique predictor groups in the independent snapshot, including outcomes, as the evaluation cohort.

The prediction schema currently identifies observations and model runs. Review machine-level and temporal dependence, label completeness, and sampling representativeness before using the observed cohort for a deployment decision. Preserve the separate evaluation dataset for a preselected challenger. Repeated model selection using the same evaluation results requires a fresh independent cohort. The dataset and raw prediction history remain local and access-controlled.

## Run the paired shadow evaluation

Install the locked MLflow dependencies, restore AI4I, and use a clean committed checkout. The tracking store must contain the AI4I champion and the registered feedback candidate. Select the candidate version explicitly and use a snapshot from the same source.

```bash
python -m src.evaluate_shadow --snapshot-id EVALUATION_SNAPSHOT_SHA256 \
  --challenger-version 1 --observed-review independent-review-001
```

`--observed-review` records a reference to the independently reviewed cohort. For a qualified demo candidate and fresh demo snapshot, use `--allow-demo` instead. `--store`, `--snapshot-store`, `--data`, and `--repository` follow the existing feedback training conventions. Candidates from a different feedback source are excluded.

The evaluator pins the current champion's registry version, run, and deployment gate evidence. The challenger loader reopens the original training snapshot, verifies the registered source, model file checksums, declared schema and classifier, and reproduces the candidate holdout metrics with the stored threshold. The models receive identical inputs and use their own previously fixed thresholds.

Both models are scored for each independent observation, with the champion first. Challenger failures are recorded and the replay continues with the next champion prediction. When either model has incomplete scores, the report records the failure counts and any available complete-model metrics. If the champion alias resolves to a different version at the end of replay, the result is incomplete and must be evaluated against the current champion.

## Review the quality gate

The `paired-shadow-replay-v1` protocol reports Average Precision, ROC-AUC, precision, recall, F1, confusion counts, prevalence, false-positive rate, and alert agreement. It also measures mean, median and p95 latency for individual local pipeline calls. These timings include scoring attempts and are hardware-dependent. They characterize the replay process and do not measure network or API response time.

| Requirement | Challenger criterion |
| --- | --- |
| Absolute screening | AP above class prevalence, recall at least 50%, false-positive rate at most 10% |
| Relative ranking | AP at least as high as the champion |
| Failure detection | At least as many true positives as the champion |
| False alarms | No more false positives than the champion |
| Complete evaluation | Both models score the full cohort and the selected champion is still current at completion |

An `eligible_for_review` result indicates that the specified criteria were met on this cohort. A `rejected` result identifies failed quality criteria. An `incomplete` result identifies a scoring failure or changed champion. The command produces JSON for all three results and returns exit code 1 for rejection or incompleteness. Input and artifact verification errors stop before the comparison. The evaluator makes no promotion or deployment mutation.

Use the [controlled promotion workflow](CONTROLLED_PROMOTION.md) to record an explicit reviewer decision and verify an approved staging selection from eligible shadow evidence.

## Inspect evidence in MLflow

Use the [tracking guide](EXPERIMENT_TRACKING.md) to open `MachineGuard AI / shadow demo` or `MachineGuard AI / shadow observed`. Each run records the pinned model identities, artifact fingerprints, training and independent evaluation snapshot IDs, review reference, metrics, latency summaries, alert agreement, and gate decision. Aggregate evidence is available at `evidence/shadow-evaluation.json` and `evidence/evaluation-snapshot.json`. Raw feedback is not included in the evidence artifacts.

The **Automated retraining** GitHub Actions workflow appends 160 controlled demo observations to a prediction store, filters out the original training cohort, and versions the independent export. It exercises the real registry champion and verified feedback challenger, blocks training snapshot reuse, and confirms that the benchmark registry is unchanged. Unit tests cover overlap prevention, alert disagreement, weak models, challenger inference failures, artifact tampering, and MLflow evidence persistence.
