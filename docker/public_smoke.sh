#!/usr/bin/env bash
# Check a public dashboard: HTTPS, the guest key, visitor limits, and services that stay private.
set -euo pipefail

project="machineguard-public-$$-$RANDOM"
secrets="$(mktemp -d)"
# Caddy issues a local certificate for names that end in .localhost.
export MACHINEGUARD_PUBLIC_DOMAIN=demo.localhost MACHINEGUARD_REQUIRE_API_KEYS=1
export MACHINEGUARD_DASHBOARD_PORT=0 MACHINEGUARD_HTTP_PORT=0 MACHINEGUARD_HTTPS_PORT=0
export MACHINEGUARD_DASHBOARD_SECRETS="$secrets/secrets.toml" MACHINEGUARD_SIMULATOR_INTERVAL=1

compose() { docker compose --project-name "$project" --profile public --profile simulator "$@"; }
keys() { compose run --rm --no-deps -T access-keys "$@"; }
cleanup() {
    local status=$?
    if (( status != 0 )); then compose logs >&2 || true; fi
    compose down --volumes || true
    rm -rf "$secrets"
}
trap cleanup EXIT

if [[ -n "${MACHINEGUARD_IMAGE:-}" ]]; then
    docker image inspect "$MACHINEGUARD_IMAGE" >/dev/null
else
    compose build api
fi
if [[ -n "${MACHINEGUARD_PROXY_IMAGE:-}" ]]; then
    docker image inspect "$MACHINEGUARD_PROXY_IMAGE" >/dev/null
else
    compose build proxy
fi
cookie_secret="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
cat > "$MACHINEGUARD_DASHBOARD_SECRETS" <<EOF
[auth]
redirect_uri = "https://$MACHINEGUARD_PUBLIC_DOMAIN/oauth2callback"
cookie_secret = "$cookie_secret"
client_id = "example"
client_secret = "example-client-secret"
server_metadata_url = "https://accounts.example.invalid/.well-known/openid-configuration"

[owner]
emails = ["owner@example.com"]
EOF
chmod 644 "$MACHINEGUARD_DASHBOARD_SECRETS"

compose run --rm -T prepare-model
keys create dashboard --role operator --client dashboard
keys create guest --role guest --client guest --requests-per-minute 6000
keys create simulator --role operator --client simulator
compose up --no-build --wait --wait-timeout 180
compose exec -T dashboard python docker/simulator_smoke.py
compose exec -T dashboard python docker/public_smoke.py

https_port="$(compose port proxy 443 | sed 's/.*://')"
http_port="$(compose port proxy 80 | sed 's/.*://')"
compose cp proxy:/data/caddy/pki/authorities/local/root.crt "$secrets/root.crt"
site="https://$MACHINEGUARD_PUBLIC_DOMAIN:$https_port"
request() {
    curl --silent --show-error --max-time 20 --noproxy '*' --cacert "$secrets/root.crt" \
        --resolve "$MACHINEGUARD_PUBLIC_DOMAIN:$https_port:127.0.0.1" \
        --resolve "$MACHINEGUARD_PUBLIC_DOMAIN:$http_port:127.0.0.1" "$@"
}
status() { request --output /dev/null --write-out '%{http_code}' "$@"; }

headers="$(request --dump-header - --output /dev/null "$site/" | tr -d '\r' | tr '[:upper:]' '[:lower:]')"
for expected in 'strict-transport-security: max-age=31536000' 'x-content-type-options: nosniff' "frame-ancestors 'none'"; do
    [[ "$headers" == *"$expected"* ]] || { echo "Missing header: $expected" >&2; exit 1; }
done
[[ "$(status "$site/_stcore/health")" == 200 && "$(status "$site/_stcore/metrics")" == 404 ]]
[[ "$(request --output /dev/null --write-out '%{redirect_url}' "http://$MACHINEGUARD_PUBLIC_DOMAIN:$http_port/")" == "https://$MACHINEGUARD_PUBLIC_DOMAIN/" ]]
head --bytes 3000000 /dev/zero > "$secrets/large"
[[ "$(status --request PUT --data-binary "@$secrets/large" "$site/_stcore/upload_file/a/b")" == 4* ]]
echo 'The site uses HTTPS, redirects HTTP, and sends the security headers.'

# The proxy shares no network with the APIs, and only the proxy listens beyond the loopback interface.
# The proxy image has no tools, so the application image looks out from the proxy's network.
from_proxy() {
    docker run --rm --network "container:$(compose ps --quiet proxy)" --entrypoint python \
        "$(docker inspect --format '{{.Config.Image}}' "$(compose ps --quiet api)")" \
        -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "$1"
}
from_proxy http://dashboard:8501/_stcore/health
if from_proxy http://api:8000/health 2>/dev/null; then
    echo 'The public proxy can reach the API.' >&2
    exit 1
fi
[[ "$(compose port dashboard 8501)" == 127.0.0.1:* ]]
[[ -z "$(docker port "$(compose ps --quiet api)")" ]]
echo 'The API stays private.'

logs="$(compose logs)"
for client in dashboard guest simulator; do
    key="$(compose exec -T dashboard cat "/access/clients/$client")"
    [[ -n "$key" && "$logs" != *"$key"* ]]
done
[[ "$logs" != *"$cookie_secret"* && "$logs" != *example-client-secret* ]]
[[ "$logs" == *'from key guest: forbidden'* ]]
echo 'The logs contain no keys or login secrets.'
