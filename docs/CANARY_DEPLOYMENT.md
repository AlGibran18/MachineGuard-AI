# Canary deployment and traffic splitting

The isolated `canary-api` Compose profile exposes a prediction gateway on port 8002. It routes traffic between the serving benchmark Champion and the previously approved staging Challenger. Every response identifies the assignment, serving route, request ID, model run and version. Challenger responses also include the approval and deployment identities.

## Prerequisites and launch

Use the same Compose project, verified image digest and matching Git checkout as the [staging deployment](STAGING_DEPLOYMENT.md). The registry must contain an eligible independent evaluation and approved feedback model, the Champion API must serve the exact benchmark identity referenced by that evaluation, and the recorded approved staging release must be running. For observed use, prepare qualified observed data and independent review. Use a separate Compose project for controlled demo traffic.

```bash
python3 docker/run_canary.py --source observed --percentage 10
python3 docker/run_canary.py --status
```

For a previously approved demo staging candidate, use `--source demo --allow-demo`. The launcher verifies the digest-pinned checkout, current approval, exact recorded staging release, live API prediction parity, and serving Champion identity before starting the gateway. It targets the gateway service explicitly. Start with an integer percentage from 0 to 10, with 10 as the default. Increases to 25% and 50% require a new [progressive rollout approval](PROGRESSIVE_CANARY_ROLLOUT.md). A percentage of 0 routes all requests to the Champion. Use the explicit rollback command to return to zero when the approval is stale or revoked. A 100% request requires [final model promotion](FINAL_MODEL_PROMOTION.md) and uses a separate pinned production backend.

Use private Codespaces port forwarding for port 8002. The port can be changed through `MACHINEGUARD_CANARY_PORT`. The `/health` endpoint returns the configured percentage, backend identities, current Challenger eligibility for routing, and the reason when disabled. The health endpoint stays ready when the Champion is available and canary traffic has fallen back.

## Predict and trace traffic

```bash
curl -sS http://127.0.0.1:8002/predict \
  -H 'Content-Type: application/json' -H 'X-Request-ID: sample-001' \
  -d '{"machine_type":"L","air_temperature_k":300.0,"process_temperature_k":310.0,"rotational_speed_rpm":1500,"torque_nm":40.0,"tool_wear_min":100}'
```

The gateway assigns a deterministic bucket from a SHA-256 hash of `X-Request-ID`. Identical IDs use the same assignment with identical percentage settings. If omitted, a generated ID is returned. The actual share approaches the configured percentage over diverse request IDs. A request ID can contain up to 128 letters, digits, dots, dashes, underscores and colons. It is routing metadata and does not make prediction requests idempotent.

Every prediction preserves the typed operating-reading schema and score, alert and model identity from the selected backend. Champion calls follow the existing operational prediction history contract. The staging API provides isolated Challenger predictions. Use `assigned_route` and `served_route` to distinguish a fallback from the original assignment.

The persistent [canary outcome journal and rollout review gate](CANARY_OUTCOME_EVALUATION.md) records a unique event and rollout ID for each attempt. Submit independently observed outcomes against these event IDs to evaluate traffic cohorts and document a rollout decision.

## Analyze traffic

`POST /analyze` accepts the same body and `X-Request-ID` header as `/predict`. It returns `prediction` with the routing and model identity, plus `explanation` and `anomaly`.

The prediction and explanation come from one response of the backend that served the request. After a fallback, the explanation describes the Champion. The gateway recomputes the margin and score before returning an explanation. If they differ, it omits `explanation` and sets `explanation_error` while keeping the route active.

Each call creates one journal event and counts toward rollout evaluation in the same way as `/predict`. The journal stores the prediction without the explanation. The anomaly result comes from the benchmark API's AI4I detector and is requested after the prediction latency is recorded. [Response fields](INFERENCE_API.md#analyze-an-observation)

## Approval-aware fallback

Before forwarding a Challenger assignment, the gateway checks that the active Champion and staging identities match the approved comparison. The staging API independently verifies approval and registry binding during prediction. The gateway also validates the returned score, threshold, alert and identity. A backend timeout, rejected request, unavailable approval, or identity mismatch disables further Challenger routing for that gateway process and redirects the assignment to the Champion. A change in the serving Champion identity has the same effect. If the Champion prediction is unavailable, the gateway responds with HTTP 503.

The disabled state remains latched until a fresh verified launch. Restore the correct approval and staging release using their existing workflows before rearming from the initial traffic stage. The benchmark services and Champion registry selection continue independently. To stop the optional gateway:

```bash
docker compose --profile canary stop canary-api
```

## Monitor routing in Prometheus

Start or keep the existing monitoring profile enabled. Prometheus scrapes `canary-api:8002/metrics` as `machineguard-canary`. Metrics use bounded route, operation, outcome and reason labels. Request IDs and individual model identifiers are omitted from metric labels.

| Metric family | Purpose |
| --- | --- |
| `machineguard_canary_assignments_total` | Original assignments by route |
| `machineguard_canary_predictions_total` | Successful predictions by serving route |
| `machineguard_canary_alerts_total` | Failure alerts by serving route |
| `machineguard_canary_backend_calls_total` | Backend calls, including validation and request errors |
| `machineguard_canary_backend_duration_seconds` | Backend call latency histogram |
| `machineguard_canary_fallbacks_total` | Redirected assignments by reason |
| `machineguard_canary_prediction_errors_total` | Unserved predictions |
| `machineguard_canary_challenger_weight_percent` and `machineguard_canary_challenger_enabled` | Configured share and live routing status |

Example PromQL for the Challenger latency percentile:

```promql
histogram_quantile(0.95, sum by (le, backend) (rate(machineguard_canary_backend_duration_seconds_bucket{operation="predict",outcome="success"}[5m])))
```

When the optional gateway is stopped, its scrape target is unavailable. Existing benchmark alert rules remain scoped to the benchmark API. Canary metrics describe routing and operational performance; real model-quality comparison requires independently labeled observed feedback.

Run `MACHINEGUARD_IMAGE="$MACHINEGUARD_IMAGE" bash docker/staging_smoke.sh` for the complete isolated synthetic staging and canary lifecycle. It tests deterministic traffic distribution, live Prometheus counters, identity changes, approval revocation, fallback and explicit rearming against the digest-pinned image. The benchmark API continues serving across these operations. The test project and its local demo state are removed afterward.
