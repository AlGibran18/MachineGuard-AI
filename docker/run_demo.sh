#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash docker/run_demo.sh REGISTRY/PACKAGE@sha256:DIGEST [--monitoring]'
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ "${1-}" == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "${2-}" != --monitoring ) ]]; then
    usage >&2
    exit 2
fi

image="$1"
if [[ ! "$image" =~ ^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+@sha256:[a-f0-9]{64}$ ]]; then
    fail 'Provide an image reference ending in a full sha256 digest.'
fi

repository="$(git rev-parse --show-toplevel)" || fail 'Run this command from a MachineGuard AI Git checkout.'
cd "$repository"
revision="$(git rev-parse --verify HEAD)"
docker compose version >/dev/null || fail 'Docker Compose v2 is required.'
docker info >/dev/null || fail 'Start Docker Engine or open a Docker-enabled Codespace.'

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker pull "$image"
fi
image_revision="$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")"
if [[ ! "$image_revision" =~ ^[a-f0-9]{40}$ ]]; then
    fail 'The image is missing a valid source revision label.'
fi
if [[ "$image_revision" != "$revision" ]]; then
    fail "Image revision $image_revision requires a matching Git checkout. Found $revision."
fi

profiles=()
if [[ "${2-}" == --monitoring ]]; then
    profiles=(--profile monitoring)
fi
compose() {
    docker compose --file "$repository/compose.yaml" "${profiles[@]}" "$@"
}

export MACHINEGUARD_IMAGE="$image"
run_id="$(compose run --rm --no-deps -T prepare-model python docker/prepare_model.py --reuse)"
if [[ ! "$run_id" =~ ^[a-f0-9]{32}$ ]]; then
    fail 'Model preparation did not return a valid MLflow run ID.'
fi

# Include the selected run in the API service configuration so Compose reloads a changed selection.
export MACHINEGUARD_DEMO_RUN_ID="$run_id"
compose up --no-build --wait --wait-timeout 120

printf 'Verified model run %s\n' "$run_id"
printf 'Dashboard  http://%s\n' "$(compose port dashboard 8501)"
if [[ "${2-}" == --monitoring ]]; then
    printf 'Prometheus  http://%s\n' "$(compose port prometheus 9090)"
    printf 'Grafana  http://%s\n' "$(compose port grafana 3000)"
    printf 'Alertmanager  http://%s\n' "$(compose port alertmanager 9093)"
fi
