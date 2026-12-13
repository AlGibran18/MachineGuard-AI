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

## Replay demo traffic

Run the check while the demo is idle so the measured count changes correspond to its three requests.

```bash
docker compose --profile monitoring exec -T dashboard python docker/monitoring_smoke.py
```

The script sends two valid AI4I benchmark observations, one of which raises an alert. It also submits a reading with zero air temperature to trigger HTTP `422`. It checks increments for both statuses, the alert, and the latency histogram. Then it waits for those counts to appear in Prometheus. The same check runs in CI alongside prediction parity and restart verification.
