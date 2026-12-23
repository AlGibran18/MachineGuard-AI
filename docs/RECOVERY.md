# Backup and disaster recovery

The recovery command exports the Compose model volume and the two recorded healthy releases into a single ZIP archive. It includes the MLflow tracking database, model artifacts, active run selection, image digests, source revisions, and monitoring settings.

For registry-driven releases, the database and artifact files also contain model versions, the champion alias, and evaluation evidence. The release records include the precise deployed version and gate evidence. Backup and recovery verify these bindings for both recorded deployments.

The anomaly detector is stored in the same MLflow database and artifact directory, so the backup includes it. Restoring an older backup without a detector prepares a new one during recovery when the AI4I source is available.

When prediction logging is enabled in the release, backup also includes an integrity-checked SQLite snapshot of prediction history and feedback. Older backups can be restored with an empty prediction history initialized by the new API. [Prediction history and feedback](PREDICTION_FEEDBACK.md)

When final model promotion has recorded decisions, backup also snapshots `mlruns/final-promotions.db` under the registry lock with the tracking database and artifacts. This preserves the source-specific production alias's decision history. Keep the feedback snapshots, canary journal, and host staging and traffic-change journals separately. Recovery starts the recorded benchmark deployment; the [final production workflow](FINAL_MODEL_PROMOTION.md) requires its own verified serving action.

## Create a backup

Use a regular Git checkout with Python 3.12 and Docker Compose v2. Start a release with the [published image launcher](GHCR.md#run-a-published-image) so it has a healthy release record. Run the following command using the same Compose project name.

```bash
python3 docker/recovery.py backup backups/machineguard-release.zip
```

The command verifies the recorded model artifacts, acquires the model preparation lock, makes a consistent SQLite database snapshot, and writes a versioned manifest with SHA-256 checksums for the state archive and release history. It uses a new file name each time.

Keep a copy of the ZIP outside the Codespace so it is available after the environment is replaced.

## Recover in a new environment

Use a checkout of the source commit recorded in the backup's `history.json` under `last_healthy.revision`. The recovery command can also be invoked by absolute path from a separate checkout containing the recovery tools when the target revision predates them. Select a new Compose project with an available dashboard port.

```bash
export COMPOSE_PROJECT_NAME=machineguard-recovered
python3 docker/recovery.py restore backups/machineguard-release.zip
bash docker/run_demo.sh --status
```

The command verifies both payload checksums before creating model resources. It checks the release image and source revision, imports the model files into the new volume, verifies the recorded model artifacts and starts the exact recorded healthy run. It records the recovered history only after the API reports that run and the stack is healthy. The recorded monitoring setting determines which services are started.

Open the dashboard on port 8501 in the Codespaces Ports panel and keep forwarded ports private. If the source stack is running on the same Docker Engine, set `MACHINEGUARD_DASHBOARD_PORT` and the [monitoring port variables](MONITORING.md) to available ports or stop the source stack before recovery.

A new environment recovers the model and release history from the backup. Prometheus time-series history and Alertmanager state start fresh. The model volume uses the usual `/state` mount so MLflow artifact URIs resolve identically after recovery.

Recovery requires an empty model volume and release history. If startup fails after importing the backup, stop the target stack with `docker compose --profile monitoring down` while keeping its volumes, then retry the same archive. A successful recovery also restores the previous release for the [rollback workflow](GHCR.md#upgrade-and-rollback).

## Verification

The Compose CI test restores an archive into a separate checkout and model volume. It compares the release records, run ID, score, threshold, and decision with the original deployment, then exercises rollback to the recovered previous release. It also checks that a modified payload is rejected before model-volume creation and that recovery cannot replace an existing release history.
