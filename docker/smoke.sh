#!/usr/bin/env bash
set -euo pipefail

project="machineguard-smoke-$$-$RANDOM"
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
    compose down --volumes || true
}
trap cleanup EXIT

if [ -n "${MACHINEGUARD_IMAGE:-}" ]; then
    docker image inspect "$MACHINEGUARD_IMAGE" >/dev/null
else
    compose build api
fi
compose run --rm -T prepare-model
compose up --no-build --wait --wait-timeout 120
address="$(compose port dashboard 8501)"
curl --fail --silent --show-error --max-time 10 "http://$address/_stcore/health"
first="$(compose exec -T dashboard python docker/smoke.py)"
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
compose up --no-build --wait --wait-timeout 120
second="$(compose exec -T dashboard python docker/smoke.py)"
if [ "$first" != "$second" ]; then
    printf 'Prediction changed after recreation.\nBefore: %s\nAfter: %s\n' "$first" "$second" >&2
    exit 1
fi
printf 'Prediction and model run preserved after container recreation.\n%s\n' "$second"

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
