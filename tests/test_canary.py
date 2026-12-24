import json
import math
from collections import Counter
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mlflow")

from fastapi.testclient import TestClient

from src.access_keys import create_key
from src.api.canary import CanaryConfig, FinalCanaryConfig, assigned_route, create_app


CHAMPION = {"model_run_id": "a" * 32, "model_version": "4", "decision_threshold": 0.5}
CHALLENGER = {"model_run_id": "b" * 32, "model_version": "1", "decision_threshold": 0.6,
              "registry_model": "machineguard-feedback-demo-candidate", "model_source": "demo",
              "approval_run_id": "c" * 32, "deployment_id": "d" * 64}
PAYLOAD = {"machine_type": "L", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
           "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100}

MODEL_FAMILIES = {"champion": "xgboost", "challenger": "logistic-regression"}
MARGIN = math.log(0.8 / 0.2)
EXPLANATION = {"method": "exact_tree_shap", "base_margin": -1.0, "raw_margin": MARGIN, "encoded_contributions": {},
               "contributions": [{"feature": "torque_nm", "value": 40.0, "contribution": MARGIN + 1.0}]}
ANOMALY = {"anomaly_score": 0.5, "is_anomaly": False, "anomaly_threshold": 0.6, "detector_model": "detector",
           "detector_version": "1", "detector_run_id": "9" * 32, "reference_dataset_sha256": "8" * 64}


@pytest.fixture(autouse=True)
def isolated_canary_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("MACHINEGUARD_CANARY_DB", str(tmp_path / "canary.sqlite3"))


def config(percentage=10):
    return CanaryConfig(percentage=percentage, allow_demo=True, champion=CHAMPION, challenger=CHALLENGER)


def request_for(route):
    return next(f"test-{index}" for index in range(1000) if assigned_route(f"test-{index}", 10) == route)


class Backends:
    def __init__(self):
        self.champion = CHAMPION.copy()
        self.challenger = CHALLENGER.copy()
        self.counts = Counter()
        self.fail = None
        self.predict_override = {}
        self.explanation_override = {}

    def __call__(self, request):
        route = "champion" if request.url.host == "api" else "challenger"
        operation = request.url.path.lstrip("/")
        self.counts[route, operation] += 1
        identity = getattr(self, route)
        if self.fail == (route, operation):
            return httpx.Response(503, json={"detail": "Unavailable"})
        if self.fail == (route, "timeout") and operation == "predict":
            raise httpx.ReadTimeout("Simulated timeout", request=request)
        if operation == "health":
            return httpx.Response(200, json={"status": "ready", **{k: v for k, v in identity.items() if k != "decision_threshold"}})
        assert json.loads(request.content) == PAYLOAD
        if operation == "detect-anomaly":
            return httpx.Response(200, json=ANOMALY)
        prediction = {**identity, "failure_probability": 0.8, "alert": True}
        if route == "champion":
            prediction["prediction_id"] = "e" * 32
        else:
            prediction.update(self.predict_override)
        if operation == "analyze":
            return httpx.Response(200, json={"prediction": prediction, "explanation": {
                **EXPLANATION, "model_family": MODEL_FAMILIES[route], **self.explanation_override}})
        return httpx.Response(200, json=prediction)


def test_deterministic_distribution_and_full_response_identity():
    assignments = Counter(assigned_route(f"sample-{n}", 10) for n in range(1000))
    assert 70 < assignments["challenger"] < 130
    assert all(assigned_route(f"sample-{n}", 0) == "champion" for n in range(100))
    assert all(assigned_route(f"sample-{n}", 100) == "challenger" for n in range(100))
    backends = Backends()
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        primary = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_for("champion")}).json()
        assert primary["assigned_route"] == primary["served_route"] == "champion"
        assert primary["model_source"] == "benchmark" and primary["prediction_id"] == "e" * 32
        for _ in range(2):
            shadow = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_for("challenger")}).json()
            assert shadow["assigned_route"] == shadow["served_route"] == "challenger"
            assert all(shadow[key] == value for key, value in CHALLENGER.items())
        assert api.get("/health").json()["challenger_enabled"] is True
        metrics = api.get("/metrics").text
        assert 'machineguard_canary_predictions_total{route="challenger"} 2.0' in metrics
        assert 'machineguard_canary_alerts_total{route="champion"} 1.0' in metrics
        assert 'machineguard_canary_backend_duration_seconds_count{backend="challenger",operation="predict",outcome="success"} 2.0' in metrics
        before = backends.counts.copy()
        assert api.post("/predict", json={}, headers={"X-Request-ID": "valid"}).status_code == 422
        assert api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": "invalid request"}).status_code == 422
        assert backends.counts == before


@pytest.mark.parametrize("failure,reason", [("revoked", "challenger_unavailable"),
                                            ("prediction", "challenger_unavailable"),
                                            ("timeout", "challenger_unavailable"),
                                            ("identity", "challenger_identity_mismatch"),
                                            ("prediction_identity", "challenger_identity_mismatch"),
                                            ("champion_changed", "champion_unverified")])
def test_canary_latches_fallback_on_failure(failure, reason):
    backends = Backends()
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        if failure == "revoked":
            backends.fail = ("challenger", "health")
        elif failure == "prediction":
            backends.fail = ("challenger", "predict")
        elif failure == "timeout":
            backends.fail = ("challenger", "timeout")
        elif failure == "identity":
            backends.challenger["approval_run_id"] = "f" * 32
        elif failure == "prediction_identity":
            backends.predict_override["model_run_id"] = "f" * 32
        else:
            backends.champion["model_version"] = "5"
        request_id = request_for("challenger")
        response = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_id})
        assert response.status_code == 200
        assert response.json()["assigned_route"] == "challenger"
        assert response.json()["served_route"] == "champion" and response.json()["fallback_reason"] == reason
        attempts = {key: count for key, count in backends.counts.items() if key[0] == "challenger"}
        backends.fail = None
        backends.challenger = CHALLENGER.copy()
        backends.predict_override.clear()
        assert api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_id}).json()["served_route"] == "champion"
        assert {key: count for key, count in backends.counts.items() if key[0] == "challenger"} == attempts
        assert api.get("/health").json()["challenger_enabled"] is False
        assert f'machineguard_canary_fallbacks_total{{reason="{reason}"}} 2.0' in api.get("/metrics").text


def test_zero_weight_and_champion_failure_do_not_route_to_challenger():
    backends = Backends()
    with TestClient(create_app(config(0), httpx.MockTransport(backends))) as api:
        assert api.post("/predict", json=PAYLOAD).json()["served_route"] == "champion"
        assert not api.get("/health").json()["challenger_enabled"]
        backends.fail = ("champion", "predict")
        assert api.post("/predict", json=PAYLOAD).status_code == 503
        assert not any(route == "challenger" for route, _ in backends.counts)
        assert "machineguard_canary_prediction_errors_total 1.0" in api.get("/metrics").text


def test_full_route_requires_final_identity_and_falls_back():
    backends = Backends()
    promotion_id = "f" * 32
    backends.challenger["promotion_id"] = promotion_id
    hosts = []
    def transport(request):
        hosts.append(request.url.host)
        return backends(request)
    with pytest.raises(ValueError, match="pinned final"):
        with TestClient(create_app(config(100), httpx.MockTransport(transport))):
            pass
    full = FinalCanaryConfig(**config(100).model_dump(), promotion_id=promotion_id)
    with TestClient(create_app(full, httpx.MockTransport(transport))) as api:
        response = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_for("champion")}).json()
        assert response["assigned_route"] == response["served_route"] == "challenger"
        assert response["promotion_id"] == promotion_id
        assert api.get("/health").json()["promotion_id"] == promotion_id
        assert "production-api" in hosts and "staging-api" not in hosts
        backends.challenger["promotion_id"] = "e" * 32
        fallback = api.post("/predict", json=PAYLOAD).json()
        assert fallback["served_route"] == "champion" and fallback["assigned_route"] == "challenger"
        assert "promotion_id" not in fallback and not api.get("/health").json()["challenger_enabled"]


def test_demo_configuration_and_startup_reject_wrong_model():
    with pytest.raises(ValueError, match="canary source"):
        with TestClient(create_app(config().model_copy(update={"allow_demo": False}), httpx.MockTransport(Backends()))):
            pass
    backends = Backends()
    backends.challenger["deployment_id"] = "f" * 64
    with pytest.raises(RuntimeError, match="not ready"):
        with TestClient(create_app(config(), httpx.MockTransport(backends))):
            pass


def test_launcher_configuration_requires_serving_evaluation_champion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "docker"))
    from run_canary import configuration

    prepared = {"selection": {"proof": {"champion": {"run_id": CHAMPION["model_run_id"],
                "model_version": CHAMPION["model_version"], "decision_threshold": CHAMPION["decision_threshold"]}}},
                "identity": {key: value for key, value in CHALLENGER.items() if key != "decision_threshold"},
                "expected": {"decision_threshold": CHALLENGER["decision_threshold"]}}
    primary = {"status": "ready", **CHAMPION}
    assert configuration(prepared, primary, 10, True) == config().model_dump()
    with pytest.raises(ValueError, match="serving Champion"):
        configuration(prepared, {**primary, "model_version": "5"}, 10, True)


def test_canary_journal_persists_unique_attempts_and_outcomes():
    backends = Backends()
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        request_id = request_for("challenger")
        first = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_id}).json()
        second = api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_id}).json()
        rollout = first["rollout_id"]
        assert rollout == second["rollout_id"] == api.get("/health").json()["rollout_id"]
        assert first["canary_event_id"] != second["canary_event_id"]
        path = f"/predictions/{first['canary_event_id']}/feedback"
        feedback = {"actual_failure": 1, "feedback_source": "demo"}
        label = api.post(path, json=feedback)
        assert label.status_code == 200 and label.json()["actual_failure"] == 1
        assert api.post(path, json=feedback).json() == label.json()
        assert api.post(path, json={**feedback, "actual_failure": 0}).status_code == 409
        assert api.post(path, json={**feedback, "feedback_source": "observed"}).status_code == 409
        assert api.post(f"/predictions/{'f' * 32}/feedback", json=feedback).status_code == 404
        backends.fail = ("champion", "predict")
        assert api.post("/predict", json=PAYLOAD, headers={"X-Request-ID": request_for("champion")}).status_code == 503
        history = api.get(f"/rollouts/{rollout}/predictions?limit=1&offset=0").json()
        assert history["total"] == 3 and history["items"][0]["status"] == "failed"
        failed = history["items"][0]["event_id"]
        assert api.post(f"/predictions/{failed}/feedback", json=feedback).status_code == 409
    with TestClient(create_app(config(), httpx.MockTransport(Backends()))) as api:
        assert api.get("/health").json()["rollout_id"] != rollout
        assert api.get("/rollouts").json()["total"] == 2
        history = api.get(f"/rollouts/{rollout}/predictions").json()
        assert history["total"] == 3 and sum(row["actual_failure"] == 1 for row in history["items"]) == 1


def test_analysis_explains_the_model_that_served_the_request():
    backends = Backends()
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        for route in ("champion", "challenger"):
            before = backends.counts.copy()
            result = api.post("/analyze", json=PAYLOAD, headers={"X-Request-ID": request_for(route)}).json()
            assert result["prediction"]["served_route"] == route
            assert result["prediction"]["model_run_id"] == getattr(backends, route)["model_run_id"]
            assert result["explanation"]["model_family"] == MODEL_FAMILIES[route]
            assert result["anomaly"] == ANOMALY
            calls = backends.counts - before
            assert calls[route, "analyze"] == 1 and not any(operation == "predict" for _, operation in calls)

        backends.fail = ("challenger", "analyze")
        fallback = api.post("/analyze", json=PAYLOAD, headers={"X-Request-ID": request_for("challenger")}).json()
        assert fallback["prediction"]["assigned_route"] == "challenger"
        assert fallback["prediction"]["served_route"] == "champion"
        assert fallback["prediction"]["fallback_reason"] == "challenger_unavailable"
        assert fallback["explanation"]["model_family"] == MODEL_FAMILIES["champion"]

        rollout = fallback["prediction"]["rollout_id"]
        events = api.get(f"/rollouts/{rollout}/predictions").json()
        assert events["total"] == 3
        assert events["items"][0]["prediction"] == fallback["prediction"]
        assert all("explanation" not in event["prediction"] for event in events["items"])


@pytest.mark.parametrize("override", [{"raw_margin": 0.0}, {"base_margin": 5.0}, {"method": "unknown"}])
def test_inconsistent_explanation_is_withheld_without_disabling_the_rollout(override):
    backends = Backends()
    backends.explanation_override = override
    backends.fail = ("champion", "detect-anomaly")
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        result = api.post("/analyze", json=PAYLOAD, headers={"X-Request-ID": request_for("challenger")}).json()
        assert result["prediction"]["served_route"] == "challenger"
        assert "explanation" not in result and result["explanation_error"]
        assert "anomaly" not in result and result["anomaly_error"]
        assert api.get("/health").json()["challenger_enabled"] is True


def test_analysis_rejects_a_challenger_identity_mismatch():
    backends = Backends()
    backends.predict_override["model_run_id"] = "f" * 32
    with TestClient(create_app(config(), httpx.MockTransport(backends))) as api:
        result = api.post("/analyze", json=PAYLOAD, headers={"X-Request-ID": request_for("challenger")}).json()
        assert result["prediction"]["fallback_reason"] == "challenger_identity_mismatch"
        assert result["explanation"]["model_family"] == MODEL_FAMILIES["champion"]


@pytest.mark.parametrize("route", ["champion", "challenger"])
@pytest.mark.parametrize(("status", "expected"), [(429, 429), (401, 503), (403, 503)])
def test_busy_backends_and_rejected_keys_keep_the_rollout(route, status, expected):
    backends, answers = Backends(), [status]

    def transport(request):
        if request.method == "POST" and answers:
            return httpx.Response(answers.pop(), headers={"Retry-After": "7"}, json={})
        return backends(request)

    with TestClient(create_app(config(), httpx.MockTransport(transport))) as api:
        headers = {"X-Request-ID": request_for(route)}
        response = api.post("/predict", json=PAYLOAD, headers=headers)
        assert response.status_code == expected and response.headers.get("Retry-After") == ("7" if status == 429 else None)
        assert api.get("/health").json()["challenger_enabled"] is True
        assert api.post("/predict", json=PAYLOAD, headers=headers).json()["served_route"] == route


def test_gateway_checks_its_clients_and_uses_its_own_key(tmp_path, monkeypatch):
    keys_file, gateway_key = tmp_path / "keys.json", tmp_path / "canary"
    user = {"X-API-Key": create_key(keys_file, "user", "operator")}
    monkeypatch.setenv("MACHINEGUARD_API_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("MACHINEGUARD_API_KEY_FILE", str(gateway_key))
    backends, sent = Backends(), []

    def transport(request):
        if request.method == "POST":
            sent.append(request.headers["X-API-Key"])
        return backends(request)

    with pytest.raises(FileNotFoundError), TestClient(create_app(config(), httpx.MockTransport(transport))):
        pass
    gateway_key.write_text("mg_first-gateway-key-0000")
    with TestClient(create_app(config(), httpx.MockTransport(transport))) as api:
        assert api.post("/predict", json=PAYLOAD).status_code == 401 and not sent
        assert api.post("/predict", json=PAYLOAD, headers=user).status_code == 200
        gateway_key.write_text("mg_second-gateway-key-0000")
        assert api.post("/analyze", json=PAYLOAD, headers=user).json()["anomaly"] == ANOMALY
        gateway_key.unlink()
        assert api.post("/predict", json=PAYLOAD, headers=user).status_code == 503
        assert api.get("/health").json()["challenger_enabled"] is True
        assert 'machineguard_http_rejections_total{reason="invalid_key"} 1.0' in api.get("/metrics").text
    assert sent == ["mg_first-gateway-key-0000", "mg_second-gateway-key-0000", "mg_second-gateway-key-0000"]
