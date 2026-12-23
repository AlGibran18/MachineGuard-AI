# Canary outcome evaluation and rollout gate

Canary routing now keeps a distinct persistent journal of valid prediction attempts. Every gateway startup opens a rollout with a unique ID and a checksummed configuration that binds both model identities and the configured traffic percentage. Every attempt receives its own canary event ID, including repeated request IDs. The journal records the original assignment, serving identity and fallback, prediction score, fixed threshold, routing latency, failures, pending attempts and independently supplied outcome. Its database is separate from the operational prediction history and persists in the Compose model volume at `/state/canary/events.sqlite3`.

## Record and review outcomes

Launch an approved gateway as documented in [canary deployment](CANARY_DEPLOYMENT.md). The `/health` response contains the current `rollout_id`, and every successful `/predict` response contains `canary_event_id` and `rollout_id`. Use the event ID to supply an independent outcome after the actual machine observation has been established.

```bash
curl -sS http://127.0.0.1:8002/predictions/CANARY_EVENT_ID/feedback \
  -H 'Content-Type: application/json' \
  -d '{"actual_failure":1,"feedback_source":"observed"}'
```

Use `demo` for a demo rollout and `observed` for an observed rollout. Feedback on failed or pending attempts is rejected. Repeating an identical outcome is idempotent, and conflicting outcomes or sources return 409. Keep the gateway private as described in the deployment guide. The local journal records the actual model score and identity and a canonical predictor fingerprint for independence checks. Outcome labels are stored in the canary journal. The existing operational feedback history remains separately accessible.

```bash
curl -sS http://127.0.0.1:8002/rollouts
curl -sS 'http://127.0.0.1:8002/rollouts/ROLLOUT_ID/predictions?limit=20&offset=0'
```

History includes attempts that failed or have yet to complete. Recreating or rearming the gateway starts a fresh rollout; prior rollouts and labels remain available. An unavailable journal prevents the gateway from reporting a successful new prediction without its audit record. An interrupted attempt remains pending until reviewed; a later prediction creates a new event.

The existing release recovery archive covers benchmark state and operational prediction history. Preserve the canary database with a separate SQLite online backup and retain its feedback snapshots for replay when moving to a fresh model volume.

## Evaluate a frozen rollout

From the matching clean checkout and the same Compose project, run the evaluation with the original candidate and shadow snapshots available in the model volume.

```bash
state() { docker compose run --rm --no-deps -T prepare-model python "$@"; }
state -m src.evaluate_canary --rollout-id ROLLOUT_ID \
  --database /state/canary/events.sqlite3 --store /state/mlruns \
  --snapshot-store /state/feedback/snapshots --data /workspace/data/raw/ai4i2020.csv \
  --repository /workspace --observed-review canary-review-001
```

For synthetic demo evidence use `--allow-demo` instead of `--observed-review`. Review observed labels and sampling representativeness independently. The evaluator reads attempts and labels in one database transaction and fingerprints that complete snapshot. It verifies the historical approval identity, current approved candidate and Champion binding, and the original independent evidence. The report excludes predictor groups found in AI4I, the candidate training snapshot, or its shadow evaluation snapshot. Every repeated request ID or repeated predictor group in the rollout is excluded from quality metrics. Fallbacks, failed attempts, identity drift and pending events remain visible in operational counts.

## Rollout gate policy

The `canary-outcome-rollout-v1` policy uses direct, identity-matched predictions from each originally assigned route. It applies the previously fixed thresholds and evaluates independent labeled observations. The two traffic groups are separate samples, so interpret the results with sample size, class balance and label coverage. These screening rules support a review decision and do not establish machine failure reliability in the field.

| Criterion | Requirement |
| --- | --- |
| Sample size | At least 20 independent labeled predictions per route |
| Class coverage | At least 5 distinct labeled predictions in each binary class per route |
| Label coverage | At least 80% of direct predictions are independent and labeled |
| Ranking and classification | Challenger AP above its class prevalence, recall at least 50%, false-positive rate at most 10% |
| Relative quality | Challenger AP and recall at least as high, and false-positive rate at most as high as Champion |
| Routing latency | Each route's p95 at most 5,000 ms for the measured gateway routing operation |
| Operational integrity | Current eligible approval, pinned identities, zero failed predictions or fallback, and no pending requests |

| Decision | Meaning |
| --- | --- |
| `advance_rollout_review` | All quality, coverage, latency and integrity criteria passed |
| `hold` | Independent data or completion coverage remains insufficient |
| `rollback_review` | The approval is stale, the rollout encountered routing problems, or quality or latency criteria failed |

The CLI prints JSON and returns 0 for advance review, 1 for hold or rollback review, and a separate error for invalid input or unreadable lineage. Each valid evaluation records a new MLflow run in `MachineGuard AI / canary outcome <source>` with the configuration and snapshot fingerprints, review reference, aggregate metrics, decision reasons and `evidence/canary-rollout-review.json`. The report excludes raw operating readings and individual request IDs. Re-evaluate as independently collected labels arrive. Use the resulting run ID with the [progressive traffic promotion workflow](PROGRESSIVE_CANARY_ROLLOUT.md) to explicitly advance the current managed stage.

The digest-pinned integration workflow exercises the separate journal, synthetic outcomes, an insufficient cohort and a complete cohort, followed by a stale approval with fallback. Unit tests check each decision, independence filters, outcome conflicts, persistence across restart and MLflow evidence.
