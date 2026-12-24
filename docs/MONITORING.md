# Monitor the API with Prometheus and Grafana

FastAPI exposes metrics on `/metrics`. The optional Compose profile runs Prometheus, which scrapes `api:8000` every five seconds on the Compose network. Prometheus serves a query interface on host loopback, and the named `prometheus-data` volume stores scraped samples across container recreation.

## Start monitoring

Build the image and prepare a verified model first if you are starting a new stack. To use a published image that includes monitoring support, pull its digest and export `MACHINEGUARD_IMAGE` before starting Compose. [Local Compose setup](DOCKER_COMPOSE.md) · [Registry image setup](GHCR.md)

```bash
docker compose --profile monitoring up --no-build --wait
docker compose --profile monitoring ps
```

Open [Prometheus on port 9090](http://127.0.0.1:9090) for ad hoc queries. In Codespaces, forward port **9090** from the **Ports** panel with **Private** visibility and open the forwarded URL. Set `MACHINEGUARD_PROMETHEUS_PORT` before startup if the host port is busy. [GitHub Codespaces port forwarding](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)

The [Streamlit dashboard](DASHBOARD.md#read-the-monitoring-page) reads the same Prometheus data for its traffic and latency charts and lists the firing alerts.

## Open the Grafana dashboard

Open [MachineGuard API in Grafana](http://127.0.0.1:3000/d/machineguard-api/machineguard-api). In Codespaces, forward port **3000** from the **Ports** panel with **Private** visibility. Open the forwarded URL and select **MachineGuard API** under **Dashboards**, or append `/d/machineguard-api/machineguard-api` to the forwarded URL. Set `MACHINEGUARD_GRAFANA_PORT` before startup if the port is busy.

Compose binds Grafana to loopback and serves the demo in read-only Viewer mode. Grafana provisions the dashboard and its Prometheus data source from the versioned files under [`monitoring/grafana`](../monitoring/grafana). The configuration connects to Prometheus on the internal Compose network.

The dashboard shows Prometheus scrape reachability, rejection and error counts, model alert counts, prediction requests by HTTP status, and the five-minute p95 latency for successful predictions. The last panel shows requests blocked by the [key, rate, and size checks](API_SECURITY.md#monitor-blocked-requests). Prediction panels combine `/predict` and `/analyze`, which the Streamlit dashboard uses. Request and alert counts reset when the API restarts. Prometheus retains its scraped history in the named volume.

## Metrics and queries

Request and duration labels contain a fixed route (`/health`, `/predict`, `/analyze`, `/explain`, or `/detect-anomaly`) and HTTP status. The alert counter has no labels. Input readings, predictions, and MLflow run IDs stay outside the metric labels. API counters reset when the API process restarts, and Prometheus keeps its scraped history on disk.

| Purpose | PromQL |
| --- | --- |
| API scrape is reachable | `up{job="machineguard-api"}` |
| Prediction requests by HTTP status | `sum by (status) (machineguard_http_requests_total{route=~"/predict|/analyze"})` |
| Rejected readings over five minutes | `sum(increase(machineguard_http_requests_total{route=~"/predict|/analyze",status="422"}[5m]))` |
| Server errors over five minutes | `sum(increase(machineguard_http_requests_total{status=~"5.."}[5m]))` |
| 95th percentile response duration for successful predictions | `histogram_quantile(0.95, sum by (le) (rate(machineguard_http_request_duration_seconds_bucket{route=~"/predict|/analyze",status="200"}[5m])))` |
| Blocked requests by reason | `sum by (reason) (increase(machineguard_http_rejections_total[1m]))` |
| Predictions that raised an alarm | `machineguard_prediction_alerts_total` |

The duration histogram measures time up to response headers. Rate and increase queries need multiple scrapes in the selected time window. [Prometheus query functions](https://prometheus.io/docs/prometheus/latest/querying/functions/)

## Operational alerts

Open the **Alerts** tab in [Prometheus on port 9090](http://127.0.0.1:9090/alerts). In Codespaces, forward port **9090** with **Private** visibility, open the forwarded URL, and select **Alerts**. Prometheus evaluates these demo rules every five seconds.

| Alert | Trigger | First checks |
| --- | --- | --- |
| `MachineGuardApiUnreachable` | Prometheus fails to scrape the API for 30 seconds | Check the API container with `docker compose --profile monitoring ps api` and inspect its logs with `docker compose --profile monitoring logs --tail=50 api`. In Prometheus, check the **Targets** page for the latest scrape error. |
| `MachineGuardPredictionServerErrors` | For one minute, at least 10% of `/predict` and `/analyze` responses in the rolling five-minute window are HTTP `5xx`, with an estimated minimum of 20 requests in that window | Review API logs and the `/predict` and `/analyze` counts grouped by HTTP status. Check whether the errors started after a deployment or model change. |

An alert is **pending** while its condition is true and the configured wait is still running. It is **firing** once that wait is met, and returns to **inactive** after the condition clears. HTTP `422` responses contribute to total request volume and count as zero server errors. Model failure alerts use a separate counter. [Prometheus alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/)

Run `bash docker/smoke.sh` from the repository root to reproduce the CI check. It runs the rule fixtures with `promtool`, uses an isolated Compose project to stop and restart the test API, and checks the availability alert in each state. The fixtures also cover server error spikes, recovery, low traffic, and rejected readings. [Prometheus rule testing](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/)

## Alert delivery demo

Open [Alertmanager on port 9093](http://127.0.0.1:9093) after starting the monitoring profile. In Codespaces, forward port **9093** from the **Ports** panel with **Private** visibility and open the forwarded URL. Set `MACHINEGUARD_ALERTMANAGER_PORT` before startup if that port is busy.

Prometheus sends active operational alerts to Alertmanager. The demo configuration groups alerts by name and severity and delivers firing and resolved notifications to the webhook in the Compose network. The receiver logs each notification and keeps the latest 50 in memory until the receiver restarts. [Alertmanager webhook configuration](https://prometheus.io/docs/alerting/latest/configuration/#webhook_config)

```bash
bash docker/smoke.sh
```

The smoke test starts its own Compose project, checks the Alertmanager configuration with `amtool`, and stops its test API. The test waits for a `firing` delivery before restarting the API, then checks that the same alert group, fingerprint, and start time appear in the `resolved` delivery.

To observe the notifications while the demo stack is running, stop only its API service and wait for a `firing` entry in the receiver logs. Press **Ctrl+C** to leave the log view.

```bash
docker compose --profile monitoring stop api
docker compose --profile monitoring logs --follow alert-webhook
```

Start the API again and watch for the corresponding `resolved` entry.

```bash
docker compose --profile monitoring up --no-build --wait api
docker compose --profile monitoring logs --follow alert-webhook
```

## Replay demo traffic

This check sends three fixed requests. For continuous traffic in the charts, start the [simulator](DOCKER_COMPOSE.md#simulate-machines), and stop it before you run this check.

Run the check while the demo is idle so the measured count changes correspond to its three requests.

```bash
docker compose --profile monitoring exec -T -e MACHINEGUARD_GRAFANA_URL=http://grafana:3000 \
  dashboard python docker/monitoring_smoke.py
```

The script sends two valid AI4I benchmark observations, one of which raises an alert. It also submits a reading with zero air temperature to trigger HTTP `422`. It checks the API counters and latency histogram, waits for Prometheus to scrape the new values, and verifies the provisioned Grafana panels through their configured data source. A successful run prints `"grafana_dashboard": "passed"`.

On a fresh API process, submit a prediction in Streamlit before running the demo to give the latency panel a baseline. The demo waits for that baseline to be scraped before sending more requests. The CI smoke test prepares this baseline by checking prediction parity first.
