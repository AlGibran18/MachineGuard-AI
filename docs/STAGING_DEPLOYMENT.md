# Approved feedback model staging deployment

The `staging-api` Compose profile serves an approved feedback candidate through an isolated FastAPI instance on port 8001. It uses the same operating-reading schema and returns the failure score, alert and fixed threshold, together with the exact registry model, source, model run, version, approval run and deployment identity. The benchmark API and dashboard keep their existing deployment workflow.

## Prepare the shared registry and snapshots

Use a Docker-enabled Codespace or local Docker environment, the matching Git checkout, and a verified digest-pinned image as described in the [artifact provenance guide](ARTIFACT_PROVENANCE.md). Restore the original AI4I data in the checkout.

```bash
export MACHINEGUARD_IMAGE='ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_VERIFIED_DIGEST'
docker pull "$MACHINEGUARD_IMAGE"
python -m src.data.restore_ai4i
```

The staging service reads the existing Compose model volume. Train, evaluate, and approve candidates using `/state/mlruns` and `/state/feedback/snapshots` in the same Compose project. The original AI4I input is available at `/workspace/data/raw/ai4i2020.csv`. For example, use the following helper for commands documented in [feedback training](FEEDBACK_TRAINING.md), [shadow evaluation](SHADOW_EVALUATION.md), and [controlled promotion](CONTROLLED_PROMOTION.md).

```bash
state() { docker compose run --rm --no-deps -T prepare-model python "$@"; }
state -m src.approve_feedback --source observed --store /state/mlruns \
  --snapshot-store /state/feedback/snapshots --data /workspace/data/raw/ai4i2020.csv \
  --repository /workspace stage
```

The candidate's original training and independent evaluation snapshots must remain available at these paths. Create feedback exports under `/state/feedback` and pass `--snapshot-store /state/feedback/snapshots` to the snapshot, training, evaluation and approval commands. The data stays in local state rather than in the Docker image. Demo testing uses the isolated demo model registry and requires an explicit `--allow-demo` flag.

## Launch and verify staging

```bash
python3 docker/run_staging.py "$MACHINEGUARD_IMAGE" --source observed
python3 docker/run_staging.py --status
```

For a previously approved demo candidate, append `--source demo --allow-demo` instead of `--source observed`. The launcher checks the image revision against the checkout and resolves the active, eligible approval to an exact selection. It reverifies the original independent shadow evidence and candidate artifact before starting the staging service. A fixed artificial observation is used to compare the expected score and alert with the real API prediction. The launcher records a healthy release only after readiness, identity and prediction parity succeed. It targets the staging service explicitly and leaves the benchmark services running.

Use private Codespaces port forwarding for port 8001. Visit `/health` for readiness and the pinned identity, and `/docs` for the request schema and interactive prediction endpoint. The staging port can be changed with `MACHINEGUARD_STAGING_PORT` before launching. Staging predictions do not write to the operational feedback database.

The [canary deployment workflow](CANARY_DEPLOYMENT.md) uses a recorded healthy staging release and serving Champion to route a configurable share of traffic through a separate gateway.

The running staging API checks the current approval journal, alias, benchmark champion and candidate registry binding on health and prediction requests. A pending, revoked, stale or replaced approval returns 503. Startup also reproduces artifact and evaluation checks; it rejects a mismatched pinned selection. Reload the staging deployment after another candidate is approved. Normal container restart retains its pinned environment, or rerun the launcher to reverify and recreate it.

The staging API also provides `POST /explain` and `POST /analyze` for the pinned model. Both check the approval in the same way as `/predict`. [Analysis responses](INFERENCE_API.md#analyze-an-observation)

## Restore a previous healthy staging deployment

Restore the exact previous approval through the [controlled approval workflow](CONTROLLED_PROMOTION.md) first, when the alias has changed. Then run:

```bash
python3 docker/run_staging.py --rollback
```

For demo rollback add `--allow-demo`. Rollback reverifies the recorded selection and current approval, starts the exact image and model, and checks prediction parity again. Use the checkout matching the recorded image revision. The separate staging release history is stored under the checkout's Git directory in `machineguard-staging/<compose-project>.db`. Status displays the last healthy and prior releases. A failed rollout attempts to restore the last healthy release if that approval is still valid. Otherwise it stops staging, preserves history and requires a valid approval before restoration.

## Reproduce the controlled demo

```bash
MACHINEGUARD_IMAGE="$MACHINEGUARD_IMAGE" bash docker/staging_smoke.sh
```

The smoke test provisions a temporary Compose project, bootstraps a benchmark champion, generates two disjoint synthetic feedback cohorts, trains and approves two candidates, and checks the staging API, approval changes, rollback, revocation and the benchmark prediction. The temporary test project is cleaned up at the end. GitHub Actions runs the same integration test against its digest-pinned candidate and published release images. Actual observed staging requires a qualified observed candidate and independently reviewed evaluation evidence.
