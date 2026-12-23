# Controlled feedback model promotion and approval

The approval workflow turns a completed [champion-challenger shadow evaluation](SHADOW_EVALUATION.md) into a documented human decision. An eligible feedback candidate can be assigned the `approved` alias in its source-specific MLflow model registry. The alias identifies a candidate ready for staging review. The existing AI4I benchmark champion and serving configuration continue to use their original registry and deployment controls.

After the managed 10%, 25%, and 50% canary stages pass independent outcome reviews, [final model promotion](FINAL_MODEL_PROMOTION.md) can assign the source-specific `production` alias and deploy a separate fully routed backend. The final decision has its own rollback history, so subsequent staging approvals do not alter an already promoted release.

## Verify and approve a challenger

Use a clean Git checkout, the locked MLflow environment, the original AI4I benchmark and both verified feedback snapshots. Evaluate a preselected challenger using an independent cohort and save the returned shadow run ID. For actual observed feedback, the candidate training and independent cohort reviews must already be recorded.

```bash
python -m src.approve_feedback --source observed approve \
  --request-id review-001 --shadow-run-id SHADOW_RUN_ID \
  --reviewer "Maintenance reviewer" --reason "Independent cohort and model evidence reviewed"
```

Replace the placeholder with the MLflow run ID. The operator supplies the reviewer identifier and reason. This local workflow records human intent and audit evidence; authentication and authorization of reviewers belong to the surrounding tracking environment. Use `--source demo --allow-demo` for isolated synthetic testing. Demo and observed aliases live in different registered models.

Before an approval, the command checks the completed shadow run, source and snapshot manifest, verifies the current champion and candidate artifacts, checks the recorded training/evaluation separation, replays the independent observations, and compares the deterministic metrics, alerts and gate decision against the original report and MLflow metrics. A changed champion, corrupted evidence or rejected comparison cannot be approved. Latency is measured again but excluded from equality checks because timings vary. The original evaluation report SHA-256, model identifiers, package fingerprint, and both snapshot IDs are bound to the approval decision.

To document a reviewer decision against a complete eligible or rejected comparison, use `reject` with the same arguments and a new request ID. Rejecting a new candidate leaves the active selection intact. Use `revoke` to withdraw an existing approval.

## Confirm staging readiness

```bash
python -m src.approve_feedback --source observed status
python -m src.approve_feedback --source observed stage
```

Status shows the current alias, selected proof, pending operation, journal consistency and decision history. Staging verifies the alias and approval journal, and replays the original separate cohort against the current champion. `ready_for_staging` identifies a verified approved selection for a later deployment operation. The stage command performs no serving or deployment mutation.

The [approved staging deployment launcher](STAGING_DEPLOYMENT.md) consumes that verified selection and checks the separate API's readiness, identity and prediction parity before recording a healthy release.

## Revoke or restore an approval

```bash
python -m src.approve_feedback --source observed revoke \
  --request-id withdraw-001 --reviewer "Maintenance reviewer" --reason "Approval withdrawn"
python -m src.approve_feedback --source observed rollback \
  --request-id restore-001 --reviewer "Maintenance reviewer" --reason "Restore previous approval"
```

Revocation clears the approved alias and records the previous selection. Rollback restores the selection before the most recent selection-changing decision, including a revoked approval. A previous approved selection must exist and its proof is reverified against the current champion. A stale proof requires a fresh independent evaluation and review.

## Audit and interruption recovery

Each source has its own `MachineGuard AI / approvals <source>` MLflow experiment. The workflow writes the decision, reviewer, reason, source commit, previous decision, before/after selection and evidence digest to `evidence/approval-decision.json`. A decision is persisted before the alias changes, and its status advances from pending to applied after the alias is verified. The local registry lock serializes approvals with the benchmark registry commands.

If an operation is interrupted, rerun the identical command with the same request ID. The pending decision retains its evidence and can reconcile an alias change that already succeeded or reverify evidence before applying an outstanding change. New decisions and staging are blocked while an operation is pending. A stale outstanding approval is aborted before alias mutation. A completed request is returned idempotently without changing the alias again. Changes to a request require a new request ID. Status identifies alias drift; staging requires the alias to match the applied journal.

The **Automated retraining** workflow tests the actual demo shadow evidence, explicitly records rejection or an eligible approval, and verifies registry isolation. Unit tests exercise approvals, a blocked weak candidate, staging, rollback, revocation, stale or tampered evidence, alias drift and interruption before and after alias mutation. Observed approval requires actual qualified observed data and an eligible independent evaluation.
