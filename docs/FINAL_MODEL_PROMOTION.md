# Final model promotion and rollback

MachineGuard can promote an approved feedback candidate from the managed 50% canary stage to full serving. The final promotion is scoped to the feedback source. The `production` alias belongs to `machineguard-feedback-observed-candidate` or the isolated `machineguard-feedback-demo-candidate` registry. The AI4I benchmark Champion remains the independently verified fallback. Full serving means 100% of requests sent to the optional MachineGuard gateway on port 8002 are assigned to the promoted model while it is healthy. The benchmark API and dashboard retain their independent deployment.

## Prerequisites and final review

Use the matching digest-pinned image and clean checkout, with the approved staging release and [managed progressive rollout](PROGRESSIVE_CANARY_ROLLOUT.md) already at 50%. Collect a new independent set of actual outcomes in the 50% rollout and evaluate it using the [canary outcome guide](CANARY_OUTCOME_EVALUATION.md). The earlier 10% and 25% managed reviews must still match their recorded journal snapshots. Request IDs and predictor groups must be independent across the three cohorts. The final 50% review must be completed within 24 hours and have an `advance_rollout_review` decision.

After reviewing all three results, run:

```bash
python3 docker/run_canary.py --source observed --percentage 100 \
  --review-run-id FINAL_50_PERCENT_REVIEW_RUN_ID \
  --request-id final-promotion-001 --reviewer reviewer-name \
  --reason 'Reviewed the independent 10, 25 and 50 percent outcome cohorts'
```

For an isolated synthetic demo use `--source demo --allow-demo` and source-matched demo evidence. The observation and approval metadata are supplied by trusted operators; authentication and authorization belong to the surrounding environment. Synthetic results demonstrate the deployment workflow and cannot establish field reliability.

The launcher verifies the managed traffic history, all three evidence fingerprints, current 50% gateway and pinned model identities. It drains the gateway, replays the 50% evaluation and original approval, rechecks its unchanged journal and the historical review snapshots, and verifies the registered model artifact. Under the registry lock it records a pending final decision, sets the source-specific `production` alias, verifies the alias and completes the decision. It then starts the internal `production-api` service, compares a fixed probe with the verified artifact and opens a fresh gateway rollout at 100%. The response and `/health` expose `promotion_id` as well as the served model identity. The transition briefly interrupts gateway service while the benchmark API continues independently.

The production backend checks the final journal and exact production registry alias on each health and prediction request. Its selection is independent of later staging approvals. A failed production call, identity mismatch, or unhealthy pinned Champion latches gateway traffic back to the benchmark Champion. This operational fallback does not silently change the registry alias or historical decisions.

## Inspect and roll back

```bash
python3 docker/run_canary.py --status
python3 docker/run_canary.py --history

docker compose run --rm --no-deps -T prepare-model python -m src.final_promotion status \
  --source observed --store /state/mlruns

python3 docker/run_canary.py --source observed --rollback-final \
  --request-id final-rollback-001 --reviewer reviewer-name \
  --reason 'Restore the previous verified production release'
```

For the first production promotion, rollback clears the source production alias and restores Champion-only gateway traffic. After multiple final promotions, rollback restores the exact previous final selection if its artifact and pinned identities still verify. If that selection cannot be verified or started, recovery clears the production alias and attempts Champion-only serving. If the Champion gateway identity cannot be restored, the optional gateway is stopped and the benchmark API retains its own deployment lifecycle. Use the final rollback command for full production or interrupted final actions; the progressive `--rollback` command remains for the partial stages. A new managed canary cycle starts from the benchmark comparison protocol and must qualify its own cohorts before another final release.

The host traffic journal records the request, review evidence, registry decision, resulting gateway identity and recovery result. The model-volume journal at `/state/mlruns/final-promotions.db` records checksummed final selections and per-source pending, applied and interrupted decisions. A pending registry decision blocks production serving until the operator resolves it with final rollback. A repeated identical applied request returns its original result without moving traffic again. Inspect current status separately. Direct edits to registry aliases or journal files invalidate the supported serving selection.

Release backups include the final decision journal alongside MLflow's tracking database and artifacts when present. Keep the separate feedback snapshots, canary outcome journal, and host staging and traffic-change histories with the recovery data. Restoring a benchmark release archive alone does not restart the production gateway; reverify the required model and source evidence before a new serving action.

The Compose smoke workflow exercises the full sequence, rejects a partial or reused final review, verifies the production alias and 100% prediction path, confirms continued production serving during a staging revocation, forces production unavailability, and tests final rollback to the unchanged benchmark. Unit tests cover independent earlier cohort evidence, source-specific aliases, idempotency, previous-selection rollback, interrupted registry decisions and failure recovery.
