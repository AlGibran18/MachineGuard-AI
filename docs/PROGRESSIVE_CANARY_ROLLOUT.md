# Progressive canary rollout and traffic promotion

MachineGuard starts a verified canary gateway at up to 10% Challenger traffic. Each increase to 25% and 50% requires fresh independent outcome evidence for the active stage and an explicit operator decision. A new gateway process establishes a new rollout ID. The benchmark API and registry Champion remain available throughout the rollout workflow. The optional canary gateway is briefly unavailable during a controlled transition while outstanding requests drain and evidence is replayed.

| Stage | Champion share | Challenger share | Requirement |
| --- | ---: | ---: | --- |
| Initial | 90% | 10% | Verified staging approval and healthy pinned backends |
| Intermediate | 75% | 25% | Successful current 10% cohort review and explicit decision |
| Extended | 50% | 50% | Fresh independent 25% cohort review and explicit decision |
| Rollback | 100% | 0% | Operator rollback, or recovery after a failed traffic transition |

The configured share is a deterministic routing target. Actual traffic balance depends on request IDs. Each stage needs its own qualified observations. The progressive stages reach 50%; the separate [final production promotion](FINAL_MODEL_PROMOTION.md) verifies all three cohorts before full serving. The policy applies to the supported launcher and assumes trusted Compose and MLflow operators with access to the project state.

## Start, evaluate and advance

Use the [verified staging deployment](STAGING_DEPLOYMENT.md) and matching digest-pinned image checkout. Keep the gateway and its operational interfaces private.

```bash
python3 docker/run_canary.py --source observed --percentage 10
python3 docker/run_canary.py --status
```

Collect independent actual outcomes and evaluate the rollout as described in the [canary outcome guide](CANARY_OUTCOME_EVALUATION.md). The JSON report must contain `advance_rollout_review`. Copy its MLflow `run_id`, review the evidence, and explicitly authorize the next step.

```bash
python3 docker/run_canary.py --source observed --percentage 25 \
  --review-run-id REVIEW_RUN_ID --request-id advance-25-001 \
  --reviewer reviewer-name --reason 'Reviewed independent outcomes at 10 percent'
```

The launcher checks the active rollout, previous successful traffic change, exact configured identities and source, fresh completed MLflow review (within 24 hours), artifact parameters and journal snapshot fingerprint. It checks the healthy gateway again before stopping it to drain any in-flight requests. With the old gateway stopped, it replays the evaluation against the unchanged journal and re-verifies current approval and original model evidence. Only then does it recreate the gateway with the higher percentage and check the new health identity and rollout ID. A changed snapshot requires a new evaluation; an incomplete or failed review never increases traffic.

At 25%, collect new observations with new request IDs and independent predictor groups. The next review must belong to the new rollout. The launcher checks these groups against the prior 10% cohort before allowing an advance to 50%.

```bash
python3 docker/run_canary.py --source observed --percentage 50 \
  --review-run-id NEW_REVIEW_RUN_ID --request-id advance-50-001 \
  --reviewer reviewer-name --reason 'Reviewed independent outcomes at 25 percent'
```

At 50%, collect another independent cohort before requesting [final production promotion](FINAL_MODEL_PROMOTION.md). The production registry and final rollback have their own decision history.

For synthetic demonstrations, use `--source demo --allow-demo` for every launch, advance and rollback, and evaluate using `--allow-demo`. Demo review evidence can only advance a demo source. The identity and reason are operator-provided audit metadata. The separate observed outcome review and access controls remain part of the operational process.

## Rollback and audit history

```bash
python3 docker/run_canary.py --source observed --rollback \
  --request-id rollback-001 --reviewer reviewer-name --reason 'Stop Challenger traffic'
python3 docker/run_canary.py --history
```

The rollback launches a Champion-only gateway at 0% using the recorded verified image and exact Champion identity, even if the Challenger approval is revoked or staging is unavailable. If the Champion identity or matching image cannot be verified, the optional gateway is stopped and the existing primary API continues its independent lifecycle. A failed transition after the gateway has been stopped also attempts this rollback. A failed preflight leaves the current gateway in place. An interrupted action remains pending until an explicit successful rollback; inspect the active gateway status and audit history before restarting at 10%.

Every managed action records its request ID, source, target percentage, reviewer, reason, timestamps, evidence fingerprints when available, outcome and resulting gateway health. The host SQLite journal lives under the checkout's Git directory at `machineguard-canary/<compose-project>.db`, separate from the model-volume outcome journal and MLflow evidence. Keep this database and the corresponding staging release history with your recovery data using SQLite online backups. The existing release recovery archive does not automatically include this traffic-change journal. `--history` displays the most recent 100 actions. Repeating an identical successful request ID returns its recorded result without changing traffic; use `--status` for current health. A different request with the same ID, an unfinished operation, or an unmanaged restarted gateway cannot advance. Use a new request ID after correcting a rejected action.

The integration smoke workflow tests the 10% to 25% to 50% sequence with separate controlled demo cohorts, rejects a partial review, skipped stage and reused review, checks idempotent retries, and restores Champion-only traffic before and after approval revocation. Unit tests exercise changed snapshots, expiry, overlapping cohorts and interrupted or failed traffic transitions.
