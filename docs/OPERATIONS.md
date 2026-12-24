# Operations guide

This page lists the commands for running, checking, and recovering a MachineGuard deployment. Each section links to the guide with the full procedure. Run the commands from the repository root with the same Compose project name.

## Before you start

- Use Docker Engine with Compose v2, Git, and Python 3.12.
- Check out the exact commit of the image you deploy. The launcher rejects a different revision.
- Keep the published ports on the loopback interface. To publish the dashboard, follow the [online demo guide](ONLINE_DEMO.md). Turn on API keys and add HTTPS before you expose an API. [API security](API_SECURITY.md)

## Deploy and check

Set the image to the digest reference in the release notes or the release workflow summary.

```bash
export MACHINEGUARD_IMAGE='ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
```

| Task | Command |
| --- | --- |
| Verify the image signature and SBOM | `python3 docker/verify_attestations.py "$MACHINEGUARD_IMAGE" "$(git rev-parse HEAD)"` |
| Deploy with monitoring | `bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --monitoring` |
| Deploy the registry champion | `bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --champion --monitoring` |
| Show the last two healthy releases | `bash docker/run_demo.sh --status` |
| Show service health | `docker compose --profile monitoring ps` |
| Start the simulated machines | `docker compose --profile simulator up --no-build --no-deps --detach simulator` |
| Stop the simulated machines | `docker compose --profile simulator stop simulator` |
| Read the logs | `docker compose logs api dashboard` |

Guides: [published images](GHCR.md) · [registry deployment](REGISTRY_DEPLOYMENT.md) · [signature verification](ARTIFACT_PROVENANCE.md) · [monitoring](MONITORING.md)

## Roll back

Choose the command for the component that changed.

| Changed component | Command | Before running it |
| --- | --- | --- |
| Application release or registry champion | `bash docker/run_demo.sh --rollback` | Check out `previous.revision` from `--status` |
| Staging model | `python3 docker/run_staging.py --rollback` | Read the recorded releases with `--status` |
| Canary traffic | `python3 docker/run_canary.py --source observed --rollback` | Supply `--request-id`, `--reviewer`, and `--reason` |
| Final promoted model | `python3 docker/run_canary.py --source observed --rollback-final` | Supply `--request-id`, `--reviewer`, and `--reason` |

Guides: [release rollback](GHCR.md#upgrade-and-rollback) · [staging](STAGING_DEPLOYMENT.md) · [canary rollout](PROGRESSIVE_CANARY_ROLLOUT.md) · [final promotion](FINAL_MODEL_PROMOTION.md)

## Back up and recover

```bash
python3 docker/recovery.py backup backups/machineguard-release.zip
```

Store the archive outside the host. To recover, check out the commit recorded in the backup and choose a new Compose project.

```bash
export COMPOSE_PROJECT_NAME=machineguard-recovered
python3 docker/recovery.py restore backups/machineguard-release.zip
```

| Included | Not included |
| --- | --- |
| MLflow database and model artifacts, anomaly detector, active selection, two healthy releases, prediction history and feedback, final promotion decisions | API keys, feedback snapshots, canary journal, host staging and traffic history, Prometheus time series, Alertmanager state |

Copy the feedback snapshots and journals separately if you need them. Restore only archives from a trusted source. [Backup and disaster recovery](RECOVERY.md)

## Respond to common problems

| Symptom | Likely cause | Action |
| --- | --- | --- |
| The launcher reports a revision mismatch | The checkout is at another commit | Check out the commit in the image revision label |
| The API stops during startup | The selected run is missing or failed verification | Read `docker compose logs api`, then rerun `docker compose run --rm prepare-model` |
| `/analyze` returns `anomaly_error` | The detector is missing or failed verification | Rerun model preparation and recreate the API. Failure predictions stay available. |
| The API returns HTTP 401 or 403 | The key is missing, revoked, or has the `viewer` or `guest` role | Run `docker compose run --rm access-keys list` and [replace the key](API_SECURITY.md#replace-or-revoke-a-key) |
| The API returns HTTP 429 | A client used its requests for this minute | Wait for the `Retry-After` time, or create a key with a higher limit |
| The history returns HTTP 503 | The prediction database is locked or unavailable | Check disk space and the API logs, then retry |
| The availability alert fires | Prometheus cannot reach the API | Check the API container health and logs |
| Canary responses come from the Champion | An approval, identity, or health check failed | Run `python3 docker/run_canary.py --status` and review the reason before rearming |
| The security audit blocks a release | A Critical finding has an available fix | Update the package, rebuild, and repeat the audit |
