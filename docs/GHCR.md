# GitHub Container Registry

MachineGuard AI publishes a shared `linux/amd64` image for model preparation, FastAPI, and Streamlit. The workflow tests the image with Compose before pushing it to `ghcr.io/algibran18/machineguard-ai`. A fresh runner pulls the published digest, verifies the source revision label, and repeats the prediction and volume persistence checks. The run summary lists the tag and full digest reference.

Pushes to `main` produce `sha-<full-git-commit>` tags. The Phase 8B and Phase 10E verification branches use `candidate-<full-git-commit>` so reviewers can test a registry image before the release workflow runs on `main`. The proxy of the [online demo](ONLINE_DEMO.md#the-proxy-image) is published to the same package with `proxy-sha-<full-git-commit>` tags. Phase 10E adds signed build provenance and SBOM attestations for the published digest. [Verify signed artifacts](ARTIFACT_PROVENANCE.md)

## Run a published image

Use a Docker-enabled Codespace or local Docker Engine with Compose v2, Git, and Python 3.12. From the release workflow summary, take the full source commit from the image tag and the full image digest reference. Check out that commit in a regular Git checkout and run the launcher from the repository. Model preparation records the revision and reads the benchmark DVC pointer and model card from the checkout. The training code comes from the image.

Copy the full digest reference from the workflow summary. If the package requires sign-in, run `docker login ghcr.io` with a GitHub personal access token (classic) that has `read:packages` and access to the package. [GHCR authentication](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#authenticating-to-the-container-registry). For signed releases, follow the [attestation verification instructions](ARTIFACT_PROVENANCE.md#verify-a-release-in-codespaces) before starting the launcher.

```bash
bash docker/run_demo.sh 'ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST' --monitoring
```

Use `--monitoring` to include Prometheus, Grafana, and Alertmanager. The launcher checks Docker availability and compares the image's revision label with checkout `HEAD` before starting Compose. If they differ, the message identifies both revisions so you can check out the matching commit and retry. The launcher pulls a missing image by digest.

Use `--champion` to resolve and deploy the verified MLflow registry version from the shared model volume. [Prepare and deploy a registry model](REGISTRY_DEPLOYMENT.md).

The first start selects a verified MLflow run in the Compose model volume. Rerun the same command with the same Compose project name to resume the stack and reuse that run after checking its model artifact. A missing or incompatible selected run is replaced only after a new run passes verification. The launcher prints the selected run ID and the published service addresses once the stack is ready.

The default dashboard port is `8501`. With monitoring enabled, Prometheus uses `9090`, Grafana uses `3000`, and Alertmanager uses `9093`. In Codespaces, select **Open in Browser** in the **Ports** panel and keep forwarded ports private.

To stop the services while keeping the model and monitoring volumes, run `docker compose --profile monitoring down` from the same checkout and Compose project. Resume with the original launcher command. The [manual Compose workflow](DOCKER_COMPOSE.md#stop-and-resume) also documents how to select a replacement model.

## Upgrade and rollback

Use the same Git checkout directory, Docker Engine, and Compose project name across releases. Keep the model volume so the previous verified MLflow run is available. The launcher records the last two distinct healthy images with their source commits, model runs, and monitoring settings. That history starts with the first release successfully started by the release-aware launcher and is stored in the local Git directory under `machineguard-releases/`.

To upgrade, use the new release's source commit and image digest. If you use monitoring, keep the `--monitoring` flag.

```bash
git switch --detach NEW_RELEASE_COMMIT
bash docker/run_demo.sh 'ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_NEW_DIGEST' --monitoring
bash docker/run_demo.sh --status
```

The status command shows `last_healthy` and `previous`. A failed startup leaves these records and the selected model marker at the last successful deployment. If the stack is unavailable after a failed update, check out the commit in `last_healthy.revision` and start that record's image digest with the launcher.

To revert a completed upgrade, take the commit from `previous.revision`, check it out, and run the rollback command. It restores the recorded image, verified model run, and monitoring setting. It checks that the API serves that exact run before recording the rollback.

```bash
git switch --detach PREVIOUS_RELEASE_COMMIT
bash docker/run_demo.sh --rollback
bash docker/run_demo.sh --status
```

CI verifies a transition between two revisions from an isolated local registry, an API health check failure, and a rollback that restores the original model run, score, and decision. Registry-driven deployments also track successive model runs within one image release.
