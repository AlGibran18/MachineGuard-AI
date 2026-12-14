# Monitor the API with Prometheus

FastAPI exposes metrics on `/metrics`. The optional Compose profile runs Prometheus, which scrapes `api:8000` every five seconds on the Compose network. Prometheus serves a query interface on host loopback, and the named `prometheus-data` volume stores scraped samples across container recreation.

## Start monitoring

Build the image and prepare a verified model first if you are starting a new stack. To use a published image that includes monitoring support, pull its digest and export `MACHINEGUARD_IMAGE` before starting Compose. [Local Compose setup](DOCKER_COMPOSE.md) · [Registry image setup](GHCR.md)

```bash
docker compose --profile monitoring up --no-build --wait
docker compose --profile monitoring ps
```

Open [Prometheus on port 9090](http://127.0.0.1:9090). In Codespaces, forward port **9090** from the **Ports** panel with private visibility and open the forwarded URL. Set `MACHINEGUARD_PROMETHEUS_PORT` before startup if the host port is busy. [GitHub Codespaces port forwarding](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)

## Metrics and queries

Request and duration labels contain a fixed route (`/health` or `/predict`) and HTTP status. The alert counter has no labels. Input readings, predictions, and MLflow run IDs stay outside the metric labels. API counters reset when the API process restarts, and Prometheus keeps its scraped history on disk.

| Purpose | PromQL |
| --- | --- |
| API scrape is reachable | `up{job="machineguard-api"}` |
| Prediction requests by HTTP status | `sum by (status) (machineguard_http_requests_total{route="/predict"})` |
| Rejected readings over five minutes | `sum(increase(machineguard_http_requests_total{route="/predict",status="422"}[5m]))` |
| Server errors over five minutes | `sum(increase(machineguard_http_requests_total{status=~"5.."}[5m]))` |
| 95th percentile response duration for successful predictions | `histogram_quantile(0.95, sum by (le) (rate(machineguard_http_request_duration_seconds_bucket{route="/predict",status="200"}[5m])))` |
| Predictions that raised an alarm | `machineguard_prediction_alerts_total` |

The duration histogram measures time up to response headers. Rate and increase queries need multiple scrapes in the selected time window. [Prometheus query functions](https://prometheus.io/docs/prometheus/latest/querying/functions/)

## Operational alerts

Open the **Alerts** tab in [Prometheus on port 9090](http://127.0.0.1:9090/alerts). In Codespaces, forward port **9090** with **Private** visibility, open the forwarded URL, and select **Alerts**. Prometheus evaluates these demo rules every five seconds.

| Alert | Trigger | First checks |
| --- | --- | --- |
| `MachineGuardApiUnreachable` | Prometheus fails to scrape the API for 30 seconds | Check the API container with `docker compose --profile monitoring ps api` and inspect its logs with `docker compose --profile monitoring logs --tail=50 api`. In Prometheus, check the **Targets** page for the latest scrape error. |
| `MachineGuardPredictionServerErrors` | For one minute, at least 10% of `/predict` responses in the rolling five-minute window are HTTP `5xx`, with an estimated minimum of 20 requests in that window | Review API logs and the `/predict` counts grouped by HTTP status. Check whether the errors started after a deployment or model change. |

An alert is **pending** while its condition is true and the configured wait is still running. It is **firing** once that wait is met, and returns to **inactive** after the condition clears. HTTP `422` responses contribute to total request volume and count as zero server errors. Model failure alerts use a separate counter. [Prometheus alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/)

Run `bash docker/smoke.sh` from the repository root to reproduce the CI check. It runs the rule fixtures with `promtool`, uses an isolated Compose project to stop and restart the test API, and checks the availability alert in each state. The fixtures also cover server error spikes, recovery, low traffic, and rejected readings. [Prometheus rule testing](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/)

## Replay demo traffic

Run the check while the demo is idle so the measured count changes correspond to its three requests.

```bash
docker compose --profile monitoring exec -T dashboard python docker/monitoring_smoke.py
```

The script sends two valid AI4I benchmark observations, one of which raises an alert. It also submits a reading with zero air temperature to trigger HTTP `422`. It checks increments for both statuses, the alert, and the latency histogram. Then it waits for those counts to appear in Prometheus. The same check runs in CI alongside prediction parity and restart verification.
