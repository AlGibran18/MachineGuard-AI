# Secure the APIs with keys and limits

All four MachineGuard APIs (benchmark, staging, canary, and production) run the same security checks before a request reaches a model. Request limits are always active. API keys are off by default, so the local demo needs no setup. Turn them on before anyone outside the host can reach an API.

| Check | Default | Response |
| --- | --- | --- |
| API key in the `X-API-Key` header | Off | `401` for a missing or unknown key |
| Role of the key | Off | `403` when a `viewer` key sends anything other than a read, or a `guest` key asks to store data |
| Requests per client | 600 per minute | `429` with a `Retry-After` header |
| Request body size | 16 KB, and 256 KB for `/analyze/batch` | `413`, even when the client does not declare the size |

A client is one key, or one address when it sends no valid key. IPv6 clients share the limit of their `/64` network. A client can use its whole minute at once, and the allowance then refills evenly. One batch request counts as 10 requests.

`GET /health` and `GET /metrics` skip these checks for container health checks and Prometheus. They contain model identifiers and total counts, but no readings or predictions. Every other route needs a key, including `/docs`.

## Roles

| Role | Can do |
| --- | --- |
| `viewer` | Read the history, quality, drift, deployment, and registry |
| `guest` | Everything a viewer can do, and analyze with `POST /analyze?save=false` and `POST /analyze/batch` for up to 100 rows. Nothing is stored. Only the benchmark API accepts these requests. |
| `operator` | Everything a viewer can do, request predictions, and record outcomes |

No key can promote or roll back a model. Those steps stay in the reviewed command-line workflow.

## Turn on keys in Docker Compose

Build or pull the application image first. Then create one key for each client that ships with MachineGuard. The keys go directly to the volume that the dashboard and the gateway read, so they are not printed.

```bash
docker compose run --rm access-keys create dashboard --role operator --client dashboard
docker compose run --rm access-keys create canary --role operator --client canary --requests-per-minute 6000
```

The optional simulator needs its own key only if you start it.

```bash
docker compose run --rm access-keys create simulator --role operator --client simulator
```

The gateway sends the requests of all its users with one key, so it needs a higher limit than a single user.

Add this line to a `.env` file in the repository root. Git ignores this file, and every later Compose command and launcher reads it.

```text
MACHINEGUARD_REQUIRE_API_KEYS=1
```

Start the services as usual. An API stops during startup if the key file is missing or invalid. Leave the variable unset to run without keys, because any value turns them on.

Create a key for another client without `--client`. The command prints it once.

```bash
docker compose run --rm access-keys create reporting --role viewer
curl --header "X-API-Key: $KEY" http://127.0.0.1:8002/rollouts
```

## Replace or revoke a key

Running APIs notice a changed key file on the next request, so none of these steps needs a restart. To replace the dashboard key, create a new one under another name and then revoke the old one.

```bash
docker compose run --rm access-keys create dashboard-2 --role operator --client dashboard
docker compose run --rm access-keys revoke dashboard
docker compose run --rm access-keys list
```

If the key file becomes unreadable while an API is running, the API answers `503` until the file is valid again.

## How keys are stored

- A key has 256 random bits. The APIs read only its SHA-256 digest from the read-only `api-keys` volume.
- The dashboard, the gateway, and the simulator read their own keys from the `client-keys` volume. The dashboard calls the API from the server, so its key never reaches the browser.
- Logs name the key that sent a rejected or changing request. They never contain its value.
- Backups do not include keys. Create new keys in a recovered project before you start it with `MACHINEGUARD_REQUIRE_API_KEYS`.

## Run without Docker

```bash
python -m src.access_keys --keys-file access/keys.json --client-keys access/clients create dashboard --role operator --client dashboard
export MACHINEGUARD_API_KEYS_FILE=access/keys.json
export MACHINEGUARD_API_KEY_FILE=access/clients/dashboard
```

The API reads `MACHINEGUARD_API_KEYS_FILE`, and the dashboard and the gateway read `MACHINEGUARD_API_KEY_FILE`. Git ignores the `access/` directory. Set `MACHINEGUARD_REQUESTS_PER_MINUTE` to change the default limit in both setups.

## Monitor blocked requests

`machineguard_http_rejections_total` counts blocked requests by reason: `invalid_key`, `forbidden`, `rate_limited`, `too_large`, or `keys_unavailable`. Grafana shows those of the benchmark API under **Blocked requests by reason**. They stay out of the request and latency metrics, so a flood of rejected requests cannot hide a server error alert. The benchmark API and the canary gateway expose this counter. Staging and production write rejections only to their logs.

The gateway returns `429` or `503` when a backend is busy or rejects the gateway key. Neither ends a canary rollout, because they say nothing about the model.

## Limits of this design

- Keys and readings travel in plain text. Put a reverse proxy with HTTPS in front of any API that leaves the host, and do not route `/metrics` through it.
- A private dashboard has no login. Anyone who can open it acts with the dashboard key. The [public setup](ONLINE_DEMO.md) adds HTTPS, a guest mode, and an owner login.
- Each API process counts requests in memory. Several processes would need a shared store, and a restart resets the counts.
- Behind a reverse proxy, all clients without a valid key share the address of the proxy.
- Grafana, Prometheus, and Alertmanager have no keys. Keep their ports on the loopback interface.

`docker/access_smoke.sh` checks these rules against running containers. CI also repeats the complete staging, canary, and promotion test with keys turned on.
