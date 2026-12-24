#!/usr/bin/env bash
set -euo pipefail

project="machineguard-smoke-$$-$RANDOM"
mismatch_checkout=""
export MACHINEGUARD_DASHBOARD_PORT=0
export MACHINEGUARD_PROMETHEUS_PORT=0
export MACHINEGUARD_GRAFANA_PORT=0
export MACHINEGUARD_ALERTMANAGER_PORT=0

compose() {
    docker compose --project-name "$project" --profile monitoring "$@"
}

cleanup() {
    status=$?
    if [ "$status" -ne 0 ]; then
        compose logs >&2 || true
    fi
    compose --profile simulator down --volumes || true
    if [[ -n "$mismatch_checkout" ]]; then
        rm -rf -- "$mismatch_checkout"
    fi
}
trap cleanup EXIT

start_published_demo() {
    COMPOSE_PROJECT_NAME="$project" bash docker/run_demo.sh "$MACHINEGUARD_IMAGE" --monitoring
}

verify_revision_guard() {
    local launcher="$PWD/docker/run_demo.sh" output
    mismatch_checkout="$(mktemp -d)"
    git clone --quiet --no-hardlinks . "$mismatch_checkout"
    git -C "$mismatch_checkout" -c user.name="MachineGuard CI" -c user.email="ci@example.invalid" \
        commit --quiet --allow-empty -m "Test a mismatched checkout revision"

    if output="$(cd "$mismatch_checkout" && COMPOSE_PROJECT_NAME="$project" bash "$launcher" "$MACHINEGUARD_IMAGE" --monitoring 2>&1)"; then
        echo 'The published-image launcher accepted a mismatched checkout.' >&2
        exit 1
    fi
    if [[ "$output" != *"requires a matching Git checkout"* ]]; then
        printf 'The launcher failed for an unexpected reason.\n%s\n' "$output" >&2
        exit 1
    fi
    [[ -z "$(docker ps -aq --filter "label=com.docker.compose.project=$project")" ]]
    [[ -z "$(docker volume ls -q --filter "label=com.docker.compose.project=$project")" ]]
    echo 'The launcher rejected a mismatched checkout before creating any containers or volumes.'
}

is_digest=false
if [[ "${MACHINEGUARD_IMAGE:-}" == *@sha256:* ]]; then
    is_digest=true
    verify_revision_guard
    start_published_demo
else
    if [[ -n "${MACHINEGUARD_IMAGE:-}" ]]; then
        docker image inspect "$MACHINEGUARD_IMAGE" >/dev/null
    else
        compose build api
    fi
    compose run --rm -T prepare-model
    compose up --no-build --wait --wait-timeout 120
fi
address="$(compose port dashboard 8501)"
curl --fail --silent --show-error --max-time 10 "http://$address/_stcore/health"
first="$(compose exec -T dashboard python docker/smoke.py)"
first_analysis="$(compose exec -T dashboard python docker/analysis_smoke.py)"
feedback="$(compose exec -T dashboard python docker/feedback_smoke.py record)"
compose exec -T api python -m src.export_feedback --database /state/predictions.sqlite3 --source demo --output /tmp/feedback-smoke.csv
compose exec -T api python -c "import csv; rows = list(csv.DictReader(open('/tmp/feedback-smoke.csv'))); assert len(rows) == 2 and {row['Machine failure'] for row in rows} == {'0', '1'}"
if [[ "$is_digest" == true ]]; then
    api_container="$(compose ps -q api)"
    start_published_demo
    [[ "$(compose ps -q api)" == "$api_container" ]]
    echo 'Repeating the launcher request preserved the running API container.'
fi
monitoring="$(compose exec -T -e MACHINEGUARD_GRAFANA_URL=http://grafana:3000 dashboard python docker/monitoring_smoke.py)"
printf '%s\n' "$monitoring"
if [[ "$monitoring" != *'"grafana_dashboard": "passed"'* ]]; then
    echo 'The monitoring smoke test did not verify the Grafana dashboard.' >&2
    exit 1
fi
grafana_address="$(compose port grafana 3000)"
curl --fail --silent --show-error --max-time 10 "http://$grafana_address/d/machineguard-api/machineguard-api" >/dev/null
alertmanager_address="$(compose port alertmanager 9093)"
curl --fail --silent --show-error --max-time 10 "http://$alertmanager_address/-/ready" >/dev/null

compose down
if [[ "$is_digest" == true ]]; then
    start_published_demo
else
    compose up --no-build --wait --wait-timeout 120
fi
second="$(compose exec -T dashboard python docker/smoke.py)"
if [ "$first" != "$second" ]; then
    printf 'Prediction changed after recreation.\nBefore: %s\nAfter: %s\n' "$first" "$second" >&2
    exit 1
fi
printf 'Prediction and model run preserved after container recreation.\n%s\n' "$second"
second_analysis="$(compose exec -T dashboard python docker/analysis_smoke.py)"
if [ "$first_analysis" != "$second_analysis" ]; then
    printf 'Analysis changed after recreation.\nBefore: %s\nAfter: %s\n' "$first_analysis" "$second_analysis" >&2
    exit 1
fi
printf 'Anomaly detector and explanation preserved after container recreation.\n%s\n' "$second_analysis"
compose exec -T dashboard python docker/feedback_smoke.py verify "$feedback"

compose exec -T prometheus /bin/promtool check config /etc/prometheus/prometheus.yml
compose exec -T alertmanager /bin/amtool check-config /etc/alertmanager/alertmanager.yml
compose run --rm --no-deps -T --entrypoint /bin/promtool \
    --volume "$PWD/monitoring/tests:/etc/prometheus/tests:ro" prometheus \
    test rules /etc/prometheus/tests/api_alerts.test.yml

wait_for_alert() {
    compose exec -T dashboard python - "$1" < docker/check_operational_alert.py
}

wait_for_notification() {
    compose exec -T dashboard python - "$@" < docker/check_alert_delivery.py
}

wait_for_alert inactive
compose stop --timeout 5 api
wait_for_alert pending
wait_for_alert firing
firing="$(wait_for_notification firing)"
printf 'Alertmanager webhook received firing: %s\n' "$firing"
compose up --no-build --wait --wait-timeout 120 api
wait_for_alert inactive
resolved="$(wait_for_notification resolved "$firing")"
printf 'Alertmanager webhook received resolved: %s\n' "$resolved"

MACHINEGUARD_SIMULATOR_INTERVAL=1 compose --profile simulator up --no-build --no-deps --detach simulator
compose exec -T dashboard python docker/simulator_smoke.py
compose --profile simulator stop --timeout 10 simulator
[[ "$(compose --profile simulator logs simulator)" == *'The simulator stopped.'* ]]
echo 'The simulator sent marked readings and stopped cleanly.'
