#!/usr/bin/env bash
set -euo pipefail

image="${MACHINEGUARD_IMAGE:?Set the digest-pinned test image.}"
source_checkout="$(git rev-parse --show-toplevel)"
checkout="$(mktemp -d)"
project="machineguard-staging-test-$$-$RANDOM"
export COMPOSE_PROJECT_NAME="$project" MACHINEGUARD_DASHBOARD_PORT=0 MACHINEGUARD_STAGING_PORT=0 MACHINEGUARD_CANARY_PORT=0
export MACHINEGUARD_PROMETHEUS_PORT=0 MACHINEGUARD_GRAFANA_PORT=0 MACHINEGUARD_ALERTMANAGER_PORT=0

compose() { docker compose --profile staging --profile canary --profile monitoring --profile production "$@"; }
cleanup() {
    local status=$?
    if [[ -f "$checkout/compose.yaml" ]]; then
        if (( status != 0 )); then compose logs >&2 || true; fi
        compose down --volumes || true
    fi
    rm -rf -- "$checkout"
}
trap cleanup EXIT

chmod 0755 "$checkout"
git clone --quiet --no-hardlinks "$source_checkout" "$checkout"
cd "$checkout"
python3 -m src.data.restore_ai4i
state() { compose run --rm --no-deps -T prepare-model python "$@"; }
approval() { state -m src.approve_feedback --source demo --allow-demo --store /state/mlruns \
    --snapshot-store /state/feedback/snapshots --data /workspace/data/raw/ai4i2020.csv --repository /workspace "$@"; }
stage() { python3 docker/run_staging.py "$image" --source demo --allow-demo; }
stage_status() { python3 docker/run_staging.py --status; }
production() { compose exec -T dashboard python docker/smoke.py; }
canary() { python3 docker/run_canary.py --source demo --allow-demo --percentage "${1:-10}"; }
promote_traffic() { python3 docker/run_canary.py --source demo --allow-demo --percentage "$1" \
    --review-run-id "$2" --request-id "$3" --reviewer ci-reviewer --reason 'Controlled traffic promotion fixture'; }
rollback_traffic() { python3 docker/run_canary.py --source demo --allow-demo --rollback \
    --request-id "$1" --reviewer ci-reviewer --reason 'Controlled Champion rollback fixture'; }
rollback_final() { python3 docker/run_canary.py --source demo --allow-demo --rollback-final \
    --request-id "$1" --reviewer ci-reviewer --reason 'Final release rollback fixture'; }
final_status() { state -m src.final_promotion status --source demo --allow-demo --store /state/mlruns; }
canary_check() { compose exec -T canary-api python - "$1" < docker/canary_smoke.py; }
outcome_check() { compose exec -T canary-api python - "$1" < docker/canary_outcome_smoke.py; }
rollout_review() { state -m src.evaluate_canary --rollout-id "$1" --database /state/canary/events.sqlite3 \
    --store /state/mlruns --snapshot-store /state/feedback/snapshots --data /workspace/data/raw/ai4i2020.csv \
    --repository /workspace --allow-demo; }
review=(--reviewer ci-reviewer --reason 'Controlled staging fixture')

if [[ -n "${MACHINEGUARD_REQUIRE_API_KEYS:-}" ]]; then
    compose run --rm --no-deps -T access-keys create dashboard --role operator --client dashboard
    compose run --rm --no-deps -T access-keys create canary --role operator --client canary --requests-per-minute 6000
fi

champion="$(state -m src.retrain_candidate --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv \
    --repository /workspace --request-id staging-bootstrap --initialize-champion --promote | jq -er '.run_id')"
bash docker/run_demo.sh "$image" --champion --monitoring
production_before="$(production)"

if stage; then
    echo 'Staging unexpectedly launched without a completed approval.' >&2
    exit 1
fi
[[ -z "$(compose ps -q staging-api)" ]]

state - "$champion" <<'PY'
import sys
from pathlib import Path
from src.api.schemas import FeedbackRequest, PredictionRequest, PredictionResponse
from src.export_feedback import export_feedback
from src.monitoring.feedback import FeedbackStore

root = Path('/state/feedback')
for name, temperature in (('training', 333.0), ('evaluation', 334.0)):
    store = FeedbackStore(root / f'{name}.sqlite3')
    store.initialize()
    for index in range(160):
        label = index % 2
        torque = 5.0 + index / 100 + 80 * label if name == 'training' else 5.2 + index / 1000 + 80 * label
        readings = PredictionRequest(machine_type='L', air_temperature_k=temperature, process_temperature_k=temperature + 10,
                                     rotational_speed_rpm=1500, torque_nm=torque, tool_wear_min=5)
        result = store.record(readings, PredictionResponse(failure_probability=0.5, alert=True,
                              decision_threshold=0.5, model_run_id=sys.argv[1], model_version='2'))
        store.label(result.prediction_id, FeedbackRequest(actual_failure=label, feedback_source='demo'))
    export_feedback(store.path, 'demo', root / f'{name}.csv')
PY

training="$(state -m src.version_feedback --feedback /state/feedback/training.csv --snapshot-store /state/feedback/snapshots \
    --data /workspace/data/raw/ai4i2020.csv | jq -er '.snapshot_id')"
evaluation="$(state -m src.version_feedback --feedback /state/feedback/evaluation.csv --snapshot-store /state/feedback/snapshots \
    --data /workspace/data/raw/ai4i2020.csv | jq -er '.snapshot_id')"
train() { state -m src.train_feedback --snapshot-id "$training" --snapshot-store /state/feedback/snapshots \
    --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv --repository /workspace --allow-demo | jq -er '.model_version'; }
shadow() { state -m src.evaluate_shadow --snapshot-id "$evaluation" --challenger-version "$1" --snapshot-store /state/feedback/snapshots \
    --store /state/mlruns --data /workspace/data/raw/ai4i2020.csv --repository /workspace --allow-demo | jq -er '.run_id'; }

version_a="$(train)"
shadow_a="$(shadow "$version_a")"
approval approve --request-id approve-staging-a --shadow-run-id "$shadow_a" "${review[@]}"
stage_a="$(stage)"
jq -e --arg version "$version_a" '.identity.model_version == $version and .identity.model_source == "demo"' <<< "$stage_a"
canary
canary_check traffic
canary_check analysis
canary
cohort="$(outcome_check partial | jq -er '.rollout_id')"
if review_result="$(rollout_review "$cohort")"; then
    echo 'Insufficient outcome data unexpectedly passed the rollout gate.' >&2
    exit 1
else
    [[ "$?" == 1 ]]
    jq -e '.decision == "hold" and .counts.attempts == 8 and .approval_valid' <<< "$review_result"
fi
if promote_traffic 25 "$(jq -er '.run_id' <<< "$review_result")" rejected-partial; then
    echo 'Partial review unexpectedly enabled a traffic promotion.' >&2
    exit 1
fi
python3 docker/run_canary.py --status | jq -e --arg rollout "$cohort" '.configured_percentage == 10 and .rollout_id == $rollout'
[[ "$(outcome_check complete | jq -er '.rollout_id')" == "$cohort" ]]
review_result="$(rollout_review "$cohort")"
jq -e '.decision == "advance_rollout_review"' <<< "$review_result"
jq -e '.counts.attempts == 48 and .counts.completed == 48 and .counts.duplicate_events == 0 and .counts.overlap_events == 0 and .groups.champion.qualified_labeled == 24 and .groups.challenger.qualified_labeled == 24 and .groups.champion.sufficient and .groups.challenger.sufficient and .approval_valid' <<< "$review_result"
jq '{decision, counts, groups, run_id}' <<< "$review_result"
review_10="$(jq -er '.run_id' <<< "$review_result")"
if promote_traffic 50 "$review_10" rejected-skip; then
    echo 'Traffic promotion skipped a mandatory stage.' >&2
    exit 1
fi
promoted_25="$(promote_traffic 25 "$review_10" promote-25)"
cohort_25="$(jq -er --arg old "$cohort" 'select(.configured_percentage == 25 and .rollout_id != $old) | .rollout_id' <<< "$promoted_25")"
[[ "$(jq -cS . <<< "$(promote_traffic 25 "$review_10" promote-25)")" == "$(jq -cS . <<< "$promoted_25")" ]]
if promote_traffic 50 "$review_10" rejected-old-review; then
    echo 'The review from the old traffic stage was reused.' >&2
    exit 1
fi
[[ "$(outcome_check partial | jq -er '.rollout_id')" == "$cohort_25" ]]
[[ "$(outcome_check complete | jq -er '.rollout_id')" == "$cohort_25" ]]
review_25="$(rollout_review "$cohort_25" | jq -er '.run_id')"
promoted_50="$(promote_traffic 50 "$review_25" promote-50)"
cohort_50="$(jq -er --arg old "$cohort_25" 'select(.configured_percentage == 50 and .rollout_id != $old and .traffic_change.evidence.reviewed_percentage == 25) | .rollout_id' <<< "$promoted_50")"
if promote_traffic 100 "$review_25" rejected-final-old; then
    echo 'Final promotion reused a review from the previous stage.' >&2
    exit 1
fi
[[ "$(outcome_check partial | jq -er '.rollout_id')" == "$cohort_50" ]]
if final_partial="$(rollout_review "$cohort_50")"; then
    echo 'Incomplete final cohort passed unexpectedly.' >&2
    exit 1
else
    [[ "$?" == 1 ]]
fi
if promote_traffic 100 "$(jq -er '.run_id' <<< "$final_partial")" rejected-final-partial; then
    echo 'A partial final cohort enabled full traffic.' >&2
    exit 1
fi
[[ "$(outcome_check complete | jq -er '.rollout_id')" == "$cohort_50" ]]
review_50="$(rollout_review "$cohort_50" | jq -er '.run_id')"
final_release="$(promote_traffic 100 "$review_50" promote-final)"
jq -e --arg version "$version_a" '.configured_percentage == 100 and .challenger.model_version == $version and (.promotion_id | length == 32)' <<< "$final_release"
final_status | jq -e --arg version "$version_a" '.alias_version == $version and .selection.evidence[2].reviewed_percentage == 50 and .pending == null'
canary_check final
python3 docker/recovery.py backup backups/final-promotion.zip
python3 - <<'PY'
import tarfile
import zipfile

with zipfile.ZipFile('backups/final-promotion.zip') as backup:
    with backup.open('model-state.tar.gz') as payload, tarfile.open(fileobj=payload, mode='r|gz') as archive:
        assert any(member.name == 'mlruns/final-promotions.db' and member.isfile() for member in archive)
PY
[[ "$(jq -cS . <<< "$(promote_traffic 100 "$review_50" promote-final)")" == "$(jq -cS . <<< "$final_release")" ]]
approval revoke --request-id revoke-staging-during-production "${review[@]}"
canary_check final
approval rollback --request-id restore-staging-during-production "${review[@]}"
compose stop production-api
canary_check fallback
rollback_final rollback-promoted | jq -e '.configured_percentage == 0 and (.challenger_enabled | not)'
final_status | jq -e '.alias_version == null and .selection == null and .pending == null'
canary_check champion-only
[[ "$(production)" == "$production_before" ]]
echo 'Final production promotion, source registry binding, staging independence, live fallback and final rollback passed.'
python3 docker/run_canary.py --history | jq -e '[.items[] | select(.state == "applied" and .request.action == "advance")] | (length == 2 and .[0].request.percentage == 50 and .[1].request.percentage == 25)'
echo 'Progressive traffic promotion, evidence replay, independent cohorts, idempotency and rollback passed.'
canary 10

blocked() {
    compose run --rm --no-deps -T --entrypoint python access-keys - <<'PY'
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from src.access_keys import client_headers
base = 'http://staging-api:8001'
payload = json.dumps(dict(machine_type='L', air_temperature_k=300.0, process_temperature_k=310.0,
                          rotational_speed_rpm=1500, torque_nm=40.0, tool_wear_min=100)).encode()
for request in (base + '/health', Request(base + '/predict', data=payload, headers={'Content-Type': 'application/json', **client_headers()})):
    try:
        urlopen(request, timeout=10)
    except HTTPError as error:
        assert error.code == 503
    else:
        raise AssertionError('A stale or revoked staging approval still accepted requests.')
PY
}

version_b="$(train)"
[[ "$version_b" != "$version_a" ]]
shadow_b="$(shadow "$version_b")"
approval approve --request-id approve-staging-b --shadow-run-id "$shadow_b" "${review[@]}"
blocked
canary_check fallback
fallback_rollout="$(python3 docker/run_canary.py --status | jq -er '.rollout_id')"
if review_result="$(rollout_review "$fallback_rollout")"; then
    echo 'A stale rollout with fallback unexpectedly passed its gate.' >&2
    exit 1
else
    [[ "$?" == 1 ]]
    jq -e '.decision == "rollback_review" and .counts.fallback >= 1 and (.approval_valid | not)' <<< "$review_result"
fi
stage_b="$(stage)"
jq -e --arg version "$version_b" '.identity.model_version == $version' <<< "$stage_b"
stage_status | jq -e --arg old "$version_a" --arg new "$version_b" '.previous.identity.model_version == $old and .last_healthy.identity.model_version == $new'
canary_check fallback
canary
canary_check rearmed

# The governance rollback restores eligibility before the deployment rollback selects that exact release.
approval rollback --request-id restore-staging-approval "${review[@]}"
blocked
canary_check fallback
restored="$(python3 docker/run_staging.py --rollback --allow-demo)"
[[ "$(jq -cS '.selection' <<< "$restored")" == "$(jq -cS '.selection' <<< "$stage_a")" ]]
echo 'Staging rollback restored the exact previously approved model.'
canary
canary_check rearmed

approval revoke --request-id revoke-staging "${review[@]}"
blocked
canary_check fallback
rollback_traffic rollback-revoked | jq -e '.configured_percentage == 0 and (.challenger_enabled | not)'
canary_check champion-only
if stage; then
    echo 'Staging launched after approval was revoked.' >&2
    exit 1
fi
[[ "$(production)" == "$production_before" ]]
echo 'Revocation blocked staging while the benchmark API preserved its original prediction.'
approval rollback --request-id restore-revoked-staging "${review[@]}"
[[ "$(jq -cS '.selection' <<< "$(stage)")" == "$(jq -cS '.selection' <<< "$stage_a")" ]]
[[ "$(production)" == "$production_before" ]]
echo 'Approved staging deployment, rollback, revocation and benchmark isolation passed.'
echo 'Canary routing, approval-aware fallback, rearming and Prometheus monitoring passed.'
echo 'Canary outcome logging, independent cohort review and rollout gates passed.'
