#!/usr/bin/env bash
set -euo pipefail

release_a="${MACHINEGUARD_IMAGE:?Set the initial digest-pinned test image.}"
registry="${RELEASE_TEST_REGISTRY:?Set the isolated CI registry repository.}"
source_checkout="$(git rev-parse --show-toplevel)"
test_checkout="$(mktemp -d)"
# The non-root application user needs to read this bind-mounted checkout.
chmod 0755 "$test_checkout"
export COMPOSE_PROJECT_NAME="machineguard-release-test-$$-$RANDOM"
export MACHINEGUARD_DASHBOARD_PORT=0

cleanup() {
    local status=$?
    if [[ -f "$test_checkout/compose.yaml" ]]; then
        if (( status != 0 )); then
            docker compose --file "$test_checkout/compose.yaml" logs >&2 || true
        fi
        docker compose --file "$test_checkout/compose.yaml" down --volumes || true
    fi
    rm -rf -- "$test_checkout"
}
trap cleanup EXIT

git clone --quiet --no-hardlinks "$source_checkout" "$test_checkout"
cd "$test_checkout"
git config user.name 'MachineGuard CI'
git config user.email 'ci@example.invalid'
revision_a="$(git rev-parse HEAD)"

publish_candidate() {
    local tag="$registry:$1" revision image
    revision="$(git rev-parse HEAD)"
    docker build \
        --build-arg "MACHINEGUARD_IMAGE_REVISION=$revision" \
        --label "org.opencontainers.image.revision=$revision" \
        --tag "$tag" . >&2
    docker push "$tag" >&2
    image="$(docker image inspect --format '{{index .RepoDigests 0}}' "$tag")"
    [[ "$image" == "$registry@sha256:"* ]]
    printf '%s\n' "$image"
}

snapshot() {
    docker compose exec -T dashboard python docker/smoke.py
}

bash docker/run_demo.sh "$release_a"
prediction_a="$(snapshot)"
history_a="$(bash docker/run_demo.sh --status)"

git commit --quiet --allow-empty -m 'Exercise a second MachineGuard release'
release_b="$(publish_candidate release-b)"
bash docker/run_demo.sh "$release_b"
prediction_b="$(snapshot)"
history_b="$(bash docker/run_demo.sh --status)"

python3 - "$history_a" "$history_b" "$prediction_a" "$prediction_b" <<'PY'
import json
import sys

history_a, history_b, prediction_a, prediction_b = map(json.loads, sys.argv[1:])
assert history_a["previous"] is None
assert history_b["previous"] == history_a["last_healthy"]
assert history_b["last_healthy"]["run_id"] == prediction_b["model_run_id"]
assert history_a["last_healthy"]["run_id"] == prediction_a["model_run_id"]
assert prediction_b["model_run_id"] != prediction_a["model_run_id"]
PY
echo 'Upgrade selected the second release and retained the first release record.'

python3 - <<'PY'
from pathlib import Path

path = Path("compose.yaml")
content = path.read_text()
start = content.index("\n  api:\n")
end = content.index("\n  dashboard:\n", start)
check = content.index("    healthcheck:\n", start, end)
failure = """    healthcheck:
      test: [CMD, python, -c, "raise SystemExit(1)"]
      interval: 1s
      timeout: 2s
      retries: 1
"""
path.write_text(content[:check] + failure + content[end:])
PY
git add compose.yaml
git commit --quiet -m 'Exercise a release with a failing API health check'
unhealthy="$(publish_candidate unhealthy)"
output_file="$test_checkout/.git/failed-release.log"
if bash docker/run_demo.sh "$unhealthy" >"$output_file" 2>&1; then
    echo 'The launcher accepted a release with an unhealthy API.' >&2
    exit 1
fi
cat "$output_file"
grep -q 'is unhealthy' "$output_file"
[[ "$(bash docker/run_demo.sh --status)" == "$history_b" ]]
selected="$(docker compose run --rm --no-deps -T prepare-model cat /state/run-id)"
python3 - "$history_b" "$selected" <<'PY'
import json
import sys

assert json.loads(sys.argv[1])["last_healthy"]["run_id"] == sys.argv[2]
PY
echo 'The unhealthy candidate preserved the release history and selected model.'

git switch --quiet --detach "$revision_a"
bash docker/run_demo.sh --rollback
prediction_rollback="$(snapshot)"
[[ "$prediction_rollback" == "$prediction_a" ]]
running_image="$(docker inspect --format '{{.Config.Image}}' "$(docker compose ps -q api)")"
[[ "$running_image" == "$release_a" ]]
restored="$(bash docker/run_demo.sh --status)"
python3 - "$restored" "$history_a" "$history_b" <<'PY'
import json
import sys

restored, history_a, history_b = map(json.loads, sys.argv[1:])
assert restored["last_healthy"] == history_a["last_healthy"]
assert restored["previous"] == history_b["last_healthy"]
PY
printf 'Rollback restored the original digest, model run, score, and decision.\n%s\n' "$prediction_rollback"
