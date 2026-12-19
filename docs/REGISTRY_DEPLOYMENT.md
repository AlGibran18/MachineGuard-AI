# Registry-driven model deployment

The Compose model volume contains the MLflow tracking database, registry, and verified model artifacts under `/state/mlruns`. The digest-pinned launcher supports a `--champion` option that resolves the MLflow alias to an exact model version, run ID, and eligible gate evidence file. Before starting the services, it verifies the artifact, model version binding, gate evidence, and source revision against the release image and checkout.

The API loads that exact selection at startup and returns `model_version` with the run ID in readiness and prediction responses. The dashboard displays the deployed version. Registry promotions change the champion alias, and an explicit deployment applies the new model. A running API keeps its loaded selection.

## Initialize the registry in Codespaces

Use a Docker-enabled Codespace, a regular Git checkout, and a verified release digest. Check out the release commit and follow the [artifact verification guide](ARTIFACT_PROVENANCE.md) before pulling the image. Use the same Compose project name for all registry commands and deployments.

```bash
export MACHINEGUARD_IMAGE='ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
docker pull "$MACHINEGUARD_IMAGE"
python -m src.data.restore_ai4i

train() {
  docker compose run --rm --no-deps -T prepare-model python -m src.track_experiment \
    --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv --repository /workspace "$@"
}
registry() {
  docker compose run --rm --no-deps -T prepare-model python -m src.model_registry \
    --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv "$@"
}

train
registry register --run-id BASELINE_RUN_ID
registry bootstrap --version BASELINE_VERSION
```

The training command prints the run ID, and registration prints the model version. Use these values in the following commands. Bootstrap the registry once for a fresh Compose project. For an existing registry, use `registry status` to inspect its champion and versions. Training inside the release image records the matching checkout revision and creates the artifacts at the shared volume path.

## Deploy and update the champion

```bash
bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --champion --monitoring
bash docker/run_demo.sh --status
```

Open the dashboard on port `8501` using private port forwarding. The displayed registry version, run ID, score, and alert come from the loaded API model. The release history includes the pinned registry version and gate evidence; the active volume selection allows service recreation with the same model.

To evaluate and deploy an independent candidate, use the [promotion gate](MODEL_REGISTRY.md#validation-quality-gate).

```bash
train --candidate xgboost
registry register --run-id CANDIDATE_RUN_ID
registry promote --version CANDIDATE_VERSION
bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --champion --monitoring
```

Use a candidate recorded under the release's source revision. An absent champion, incompatible source revision, mismatched registry version, missing gate evidence, or invalid model artifact stops staging before the deployment changes the services. A same-image rollout that fails after startup begins attempts to restore the previously recorded healthy selection. The launcher records a deployment only after the API reports the expected version and run.

## Roll back or recover a deployment

```bash
bash docker/run_demo.sh --rollback
bash docker/run_demo.sh --status
```

The release history tracks the last two distinct healthy image/model-run combinations, including successive versions of the same image. Rollback stages the exact recorded version and evidence, then verifies API readiness. To change the champion alias in the registry itself, use `registry rollback` and deploy that champion when appropriate.

Use the [backup and recovery commands](RECOVERY.md) to export the registry database, gate evidence, artifacts, active selection, and release history. Recovery verifies both recorded model identities before restarting the saved deployment. Registry metadata is preserved alongside the legacy release records so older releases can still be restored.

GitHub Actions exercises champion resolution, a registry alias change while the old model serves, an unhealthy rollout and recovery, successful deployment, same-image rollback, service recreation, and backup recovery into a fresh Compose project.
