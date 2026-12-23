#!/usr/bin/env bash
set -euo pipefail

image="${MACHINEGUARD_IMAGE:?Set the digest-pinned test image.}"
source_checkout="$(git rev-parse --show-toplevel)"
checkout="$(mktemp -d)"
recovery_checkout=""
project="machineguard-registry-test-$$-$RANDOM"
recovery_project="$project-recovery"
export COMPOSE_PROJECT_NAME="$project" MACHINEGUARD_DASHBOARD_PORT=0

cleanup() {
    local status=$?
    for entry in "$project:$checkout" "$recovery_project:$recovery_checkout"; do
        local name="${entry%%:*}" path="${entry#*:}"
        if [[ -n "$path" && -f "$path/compose.yaml" ]]; then
            if (( status != 0 )); then
                docker compose --project-name "$name" --file "$path/compose.yaml" logs >&2 || true
            fi
            docker compose --project-name "$name" --file "$path/compose.yaml" down --volumes || true
        fi
    done
    [[ -z "$recovery_checkout" ]] || rm -rf -- "$recovery_checkout"
    rm -rf -- "$checkout"
}
trap cleanup EXIT

chmod 0755 "$checkout"
git clone --quiet --no-hardlinks "$source_checkout" "$checkout"
cd "$checkout"
python3 -m src.data.restore_ai4i

compose() { docker compose "$@"; }
registry() {
    compose run --rm --no-deps -T prepare-model python -m src.model_registry \
        --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv "$@"
}
train() {
    compose run --rm --no-deps -T prepare-model python -m src.track_experiment \
        --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv --repository /workspace "$@" | jq -er '.run_id'
}
snapshot() { compose exec -T dashboard python docker/smoke.py; }
deploy() { bash docker/run_demo.sh "$image" --champion; }

if deploy; then
    echo 'Deployment succeeded without a registry champion.' >&2
    exit 1
fi
[[ -z "$(compose ps -q api)" ]]
baseline_run="$(train)"
baseline="$(registry register --run-id "$baseline_run" | jq -er '.version')"
registry bootstrap --version "$baseline"
deploy
prediction_a="$(snapshot)"
feedback_a="$(compose exec -T dashboard python docker/feedback_smoke.py record)"
history_a="$(bash docker/run_demo.sh --status)"
jq -e --arg version "$baseline" --arg run "$baseline_run" '.model_version == $version and .model_run_id == $run' <<< "$prediction_a"

candidate_run="$(train --candidate xgboost)"
candidate="$(registry register --run-id "$candidate_run" | jq -er '.version')"
registry promote --version "$candidate" | jq -e --arg version "$candidate" '.champion == $version'
[[ "$(snapshot)" == "$prediction_a" ]]
echo 'Changing the registry alias preserved the running model.'

python3 - "$candidate" <<'PY'
import sys
from pathlib import Path

path = Path('compose.yaml')
content = path.read_text()
start = content.index('\n  api:\n')
end = content.index('\n  dashboard:\n', start)
section = content[start:end]
old = "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"
new = f"import os; assert os.getenv('MACHINEGUARD_MODEL_VERSION') != '{sys.argv[1]}'; " + old
assert old in section
section = section.replace(old, new).replace('interval: 5s', 'interval: 1s').replace('retries: 12', 'retries: 3')
path.write_text(content[:start] + section + content[end:])
PY
if deploy > "$checkout/.git/failed-model.log" 2>&1; then
    echo 'The launcher accepted an unhealthy registry deployment.' >&2
    exit 1
fi
cat "$checkout/.git/failed-model.log"
grep -q 'Restored the prior healthy model' "$checkout/.git/failed-model.log"
[[ "$(bash docker/run_demo.sh --status)" == "$history_a" ]]
[[ "$(snapshot)" == "$prediction_a" ]]
git restore -- compose.yaml
echo 'A failed registry rollout restored the previously healthy version.'

deploy
prediction_b="$(snapshot)"
feedback_b="$(compose exec -T dashboard python docker/feedback_smoke.py record)"
history_b="$(bash docker/run_demo.sh --status)"
jq -e --arg version "$candidate" --arg run "$candidate_run" '.model_version == $version and .model_run_id == $run' <<< "$prediction_b"
compose exec -T dashboard python docker/analysis_smoke.py | jq -e --arg version "$candidate" --arg run "$candidate_run" \
    '.prediction.model_version == $version and .prediction.model_run_id == $run and .explanation.method == "exact_tree_shap"'
jq -e --arg old "$baseline" --arg new "$candidate" '.previous.model_version == $old and .last_healthy.model_version == $new' <<< "$history_b"
bash docker/run_demo.sh --rollback
[[ "$(snapshot)" == "$prediction_a" ]]
compose exec -T dashboard python docker/feedback_smoke.py verify "$feedback_a"
compose exec -T dashboard python docker/feedback_smoke.py verify "$feedback_b"
registry status | jq -e --arg version "$candidate" '.champion == $version'
echo 'Deployment rollback restored the exact version while the registry champion remained independently selected.'

compose down
compose up --no-build --wait --wait-timeout 120
[[ "$(snapshot)" == "$prediction_a" ]]
restored_history="$(bash docker/run_demo.sh --status)"
backup="$checkout/.git/registry-recovery.zip"
python3 docker/recovery.py backup "$backup"

recovery_checkout="$(mktemp -d)"
chmod 0755 "$recovery_checkout"
git clone --quiet --no-hardlinks "$checkout" "$recovery_checkout"
cd "$recovery_checkout"
export COMPOSE_PROJECT_NAME="$recovery_project"
python3 docker/recovery.py restore "$backup"
[[ "$(bash docker/run_demo.sh --status)" == "$restored_history" ]]
[[ "$(snapshot)" == "$prediction_a" ]]
compose exec -T dashboard python docker/feedback_smoke.py verify "$feedback_a"
compose exec -T dashboard python docker/feedback_smoke.py verify "$feedback_b"
bash docker/run_demo.sh --rollback
[[ "$(snapshot)" == "$prediction_b" ]]
echo 'Registry deployment identity and previous-version rollback survived backup and recovery.'
