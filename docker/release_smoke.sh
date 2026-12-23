#!/usr/bin/env bash
set -euo pipefail

release_a="${MACHINEGUARD_IMAGE:?Set the initial digest-pinned test image.}"
registry="${RELEASE_TEST_REGISTRY:?Set the isolated CI registry repository.}"
source_checkout="$(git rev-parse --show-toplevel)"
test_checkout="$(mktemp -d)"
# The non-root application user needs to read this bind-mounted checkout.
chmod 0755 "$test_checkout"
source_project="machineguard-release-test-$$-$RANDOM"
recovery_project="$source_project-recovery"
recovery_checkout=""
export COMPOSE_PROJECT_NAME="$source_project"
export MACHINEGUARD_DASHBOARD_PORT=0

cleanup() {
    local status=$?
    if [[ -f "$test_checkout/compose.yaml" ]]; then
        if (( status != 0 )); then
            docker compose --project-name "$source_project" --file "$test_checkout/compose.yaml" logs >&2 || true
        fi
        docker compose --project-name "$source_project" --file "$test_checkout/compose.yaml" down --volumes || true
    fi
    if [[ -n "$recovery_checkout" && -f "$recovery_checkout/compose.yaml" ]]; then
        if (( status != 0 )); then
            docker compose --project-name "$recovery_project" --file "$recovery_checkout/compose.yaml" logs >&2 || true
        fi
        docker compose --project-name "$recovery_project" --file "$recovery_checkout/compose.yaml" down --volumes || true
    fi
    if [[ -n "$recovery_checkout" ]]; then
        rm -rf -- "$recovery_checkout"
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

analysis() {
    docker compose exec -T dashboard python docker/analysis_smoke.py
}

bash docker/run_demo.sh "$release_a"
prediction_a="$(snapshot)"
analysis_a="$(analysis)"
history_a="$(bash docker/run_demo.sh --status)"

git commit --quiet --allow-empty -m 'Exercise a second MachineGuard release'
revision_b="$(git rev-parse HEAD)"
git branch recovery-fixture-b "$revision_b"
release_b="$(publish_candidate release-b)"
bash docker/run_demo.sh "$release_b"
prediction_b="$(snapshot)"
[[ "$(analysis | jq -cS '.anomaly')" == "$(jq -cS '.anomaly' <<< "$analysis_a")" ]]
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

backup_archive="$test_checkout/.git/machineguard-recovery.zip"
corrupt_archive="$test_checkout/.git/machineguard-corrupt.zip"
python3 docker/recovery.py backup "$backup_archive"
[[ "$(snapshot)" == "$prediction_a" ]]

python3 - "$backup_archive" "$corrupt_archive" <<'PY'
import sys
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as source, ZipFile(sys.argv[2], "w") as target:
    for name in source.namelist():
        data = source.read(name)
        if name == "model-state.tar.gz":
            data += b"intentionally corrupted"
        target.writestr(name, data)
PY

recovery_checkout="$(mktemp -d)"
chmod 0755 "$recovery_checkout"
git clone --quiet --no-hardlinks "$test_checkout" "$recovery_checkout"
cd "$recovery_checkout"
[[ "$(git rev-parse HEAD)" == "$revision_a" ]]
export COMPOSE_PROJECT_NAME="$recovery_project"
if failure="$(python3 docker/recovery.py restore "$corrupt_archive" 2>&1)"; then
    echo 'Recovery accepted the damaged backup.' >&2
    exit 1
fi
[[ "$failure" == *"Backup checksum mismatch"* ]]
[[ -z "$(docker volume ls -q --filter "label=com.docker.compose.project=$recovery_project")" ]]
echo 'The corrupt backup was rejected before creating a model volume.'

python3 docker/recovery.py restore "$backup_archive"
[[ "$(bash docker/run_demo.sh --status)" == "$restored" ]]
[[ "$(snapshot)" == "$prediction_a" ]]
[[ "$(analysis)" == "$analysis_a" ]]
echo 'Recovery into a fresh checkout and model volume preserved the release history, prediction, and analysis.'

if failure="$(python3 docker/recovery.py restore "$backup_archive" 2>&1)"; then
    echo 'Recovery accepted an existing release history.' >&2
    exit 1
fi
[[ "$failure" == *"without recorded releases"* ]]
[[ "$(snapshot)" == "$prediction_a" ]]

git switch --quiet --detach "$revision_b"
bash docker/run_demo.sh --rollback
[[ "$(snapshot)" == "$prediction_b" ]]
echo 'The previous release and its model were also recovered and verified.'
