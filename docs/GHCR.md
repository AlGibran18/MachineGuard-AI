# GitHub Container Registry

MachineGuard AI publishes a shared `linux/amd64` image for model preparation, FastAPI, and Streamlit. The workflow tests the image with Compose before pushing it to `ghcr.io/algibran18/machineguard-ai`. A fresh runner pulls the published digest, verifies the source revision label, and repeats the prediction and volume persistence checks. The run summary lists the tag and full digest reference.

Pushes to `main` produce `sha-<full-git-commit>` tags. The Phase 8B verification branch uses `candidate-<full-git-commit>` so reviewers can test a registry image before the release workflow runs on `main`.

## Run a published image

Use a Docker-enabled Codespace or local Docker Engine with Compose v2. Check out the source commit used to build the image in a regular Git checkout. Model preparation records that revision and reads the benchmark DVC pointer and model card from the checkout. The training code comes from the image.

Copy the full digest reference from the workflow summary. If the package requires sign-in, run `docker login ghcr.io` with a GitHub personal access token (classic) that has `read:packages` and access to the package. [GHCR authentication](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#authenticating-to-the-container-registry)

```bash
export MACHINEGUARD_IMAGE='ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
docker pull "$MACHINEGUARD_IMAGE"
docker compose run --rm prepare-model
docker compose up --no-build --wait
```

Open the dashboard on port `8501`. In Codespaces, use **Ports → Open in Browser** and keep the port private. The first preparation selects a verified MLflow run and stores it in the named volume.

To restart the same stack, keep the same Compose project name and set `MACHINEGUARD_IMAGE` to the same digest in the shell. Then run `docker compose up --no-build --wait`. To prepare a replacement model, run `docker compose run --rm prepare-model` again before restarting the API. [Compose lifecycle and logs](DOCKER_COMPOSE.md)
