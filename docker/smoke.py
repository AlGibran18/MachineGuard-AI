"""Compare the live Compose API response with fields rendered by Streamlit."""

import json
import os
import re
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from src.access_keys import client_headers


BENCHMARK_THRESHOLD = 0.16947101056575775
SAMPLE_READING = {
    "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
    "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192,
}


def badges(app: AppTest) -> list[str]:
    """Read badge labels without their color and icon markup."""
    text = " ".join(item.value for item in app.markdown)
    return [re.sub(r"^:material/\w+:\s*", "", label) for label in re.findall(r":\w+-badge\[([^\]]*)\]", text)]


def main() -> None:
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], headers=client_headers(), timeout=10.0) as client:
        health = client.get("/health").raise_for_status().json()
        analysis = client.post("/analyze", json=SAMPLE_READING).raise_for_status().json()
        detail = client.get(f"/predictions/{analysis['prediction']['prediction_id']}").raise_for_status().json()
        drift = client.get("/drift").raise_for_status().json()
        promotions = client.get("/promotions").raise_for_status().json()
        deployment = client.get("/deployment").raise_for_status().json()
    response, explanation, anomaly = analysis["prediction"], analysis["explanation"], analysis["anomaly"]
    assert detail["readings"] == SAMPLE_READING and detail["explanation"] == explanation
    assert detail["detector_run_id"] == anomaly["detector_run_id"]
    assert drift["reference_observations"] == 7000 and drift["predictions"] >= 1
    assert {item["source"] for item in promotions} == {"demo", "observed"}
    assert health["status"] == "ready" and health["model_run_id"] == response["model_run_id"]
    assert health.get("model_version") == response.get("model_version")
    assert re.fullmatch(r"[a-f0-9]{32}", response["prediction_id"])
    assert response["predicted_at"].endswith("+00:00")
    assert response["decision_threshold"] == BENCHMARK_THRESHOLD
    assert response["alert"] == (response["failure_probability"] >= response["decision_threshold"])

    entrypoint = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    dashboard = AppTest.from_file(str(entrypoint), default_timeout=20).run()
    assert "API online" in badges(dashboard)
    for page in ("history", "batch", "machines", "monitoring", "registry", "analysis"):
        dashboard.switch_page(f"views/{page}.py").run()
        assert not dashboard.exception and not dashboard.error, page
        # The registry page must point out a champion that is not deployed. No other warning is expected.
        champion, serving = deployment["registry"]["champion"], deployment["model"]["version"]
        differs = page == "registry" and champion is not None and champion != serving
        warnings = [warning.value for warning in dashboard.warning]
        assert len(warnings) == differs, (page, warnings)
        assert not differs or f"Version {champion} is the champion" in warnings[0], warnings
        assert "API online" in badges(dashboard), page
    next(button for button in dashboard.button if button.label == "Run analysis").click().run()
    assert not dashboard.exception
    assert [(item.label, item.value) for item in dashboard.metric] == [
        ("Failure score", f"{response['failure_probability']:.2%}"),
        ("Alert threshold", f"{response['decision_threshold']:.2%}"),
        ("Anomaly score", f"{anomaly['anomaly_score']:.4f}"),
        ("Anomaly threshold", f"{anomaly['anomaly_threshold']:.4f}"),
    ]
    assert dashboard.dataframe[0].value["Contribution (log-odds)"].tolist() == [
        item["contribution"] for item in explanation["contributions"]
    ]
    assert len(dashboard.get("vega_lite_chart")) == 1
    assert [item.value for item in dashboard.code] == [response["model_run_id"], anomaly["detector_run_id"]]
    if response.get("model_version") is not None:
        assert f"Registry model version {response['model_version']}" in [caption.value for caption in dashboard.caption]
    expected = "Failure alert" if response["alert"] else "No failure alert"
    assert expected in badges(dashboard)
    expected = "Unusual readings" if anomaly["is_anomaly"] else "Within the reference range"
    assert expected in badges(dashboard)
    print(json.dumps({key: value for key, value in response.items() if key not in ("prediction_id", "predicted_at")}, sort_keys=True))


if __name__ == "__main__":
    main()
