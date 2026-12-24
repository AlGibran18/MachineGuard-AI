#!/usr/bin/env bash
# Check the API with keys: startup, roles, limits, the dashboard, rotation, and logs without secrets.
set -euo pipefail

project="machineguard-access-$$-$RANDOM"
export MACHINEGUARD_DASHBOARD_PORT=0 MACHINEGUARD_PROMETHEUS_PORT=0 MACHINEGUARD_ALERTMANAGER_PORT=0
export MACHINEGUARD_GRAFANA_PORT=0 MACHINEGUARD_REQUIRE_API_KEYS=1

compose() { docker compose --project-name "$project" --profile monitoring "$@"; }
keys() { compose run --rm --no-deps -T access-keys "$@"; }
cleanup() {
    local status=$?
    if (( status != 0 )); then compose logs >&2 || true; fi
    compose --profile simulator down --volumes || true
}
trap cleanup EXIT

if [[ -n "${MACHINEGUARD_IMAGE:-}" ]]; then
    docker image inspect "$MACHINEGUARD_IMAGE" >/dev/null
else
    compose build api
fi
compose run --rm -T prepare-model
if compose up --no-build --no-deps --wait --wait-timeout 120 api; then
    echo 'The API started without its key file.' >&2
    exit 1
fi
missing="$(compose logs api)"
[[ "$missing" == *'Create a key before starting the API.'* ]]
compose rm --stop --force api >/dev/null
echo 'The API refused to start without its key file.'

keys create dashboard --role operator --client dashboard
viewer="$(keys create reader --role viewer)"
limited="$(keys create limited --role operator --requests-per-minute 5)"
compose up --no-build --wait --wait-timeout 120
compose exec -T dashboard python docker/smoke.py
compose exec -T dashboard python docker/analysis_smoke.py
compose exec -T dashboard python docker/feedback_smoke.py record >/dev/null
compose exec -T dashboard python docker/monitoring_smoke.py

# Keys go through standard input, so they never appear in a process list.
printf '%s\n%s\n' "$viewer" "$limited" | compose exec -T dashboard python docker/access_smoke.py limits
rotated="$(compose exec -T dashboard cat /access/clients/dashboard)"
keys create dashboard-2 --role operator --client dashboard
keys revoke dashboard
printf '%s\n' "$rotated" | compose exec -T dashboard python docker/access_smoke.py revoked
compose exec -T dashboard python docker/smoke.py
echo 'The dashboard key was rotated without a restart.'

# The simulator waits for its key instead of failing.
MACHINEGUARD_SIMULATOR_INTERVAL=1 compose --profile simulator up --no-build --no-deps --detach simulator
keys create simulator --role operator --client simulator
compose exec -T dashboard python docker/simulator_smoke.py
simulator="$(compose --profile simulator exec -T simulator cat /access/clients/simulator)"
compose --profile simulator stop --timeout 10 simulator
echo 'The simulator sent readings with its own key.'

logs="$(compose --profile simulator logs)"
current="$(compose exec -T dashboard cat /access/clients/dashboard)"
for key in "$viewer" "$limited" "$rotated" "$current" "$simulator"; do
    if [[ -z "$key" || "$logs" == *"$key"* ]]; then
        echo 'A key is empty or appears in the logs.' >&2
        exit 1
    fi
done
[[ "$logs" == *"from key reader: forbidden"* && "$logs" == *"from key limited: rate_limited"* ]]
echo 'The logs name the keys without their values.'
