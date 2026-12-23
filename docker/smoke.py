"""Compare the live Compose API response with fields rendered by Streamlit."""

import json
import os
import re
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest


SAMPLE_READING = {
    "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
    "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192,
}


def badges(app: AppTest) -> list[str]:
    """Read badge labels without their color and icon markup."""
    text = " ".join(item.value for item in app.markdown)
    return [re.sub(r"^:material/\w+:\s*", "", label) for label in re.findall(r":\w+-badge\[([^\]]*)\]", text)]


def main() -> None:
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], timeout=10.0) as client:
        health = client.get("/health").raise_for_status().json()
        analysis = client.post("/analyze", json=SAMPLE_READING).raise_for_status().json()
    response, explanation, anomaly = analysis["prediction"], analysis["explanation"], analysis["anomaly"]
    assert health["status"] == "ready" and health["model_run_id"] == response["model_run_id"]
    assert health.get("model_version") == response.get("model_version")
    assert re.fullmatch(r"[a-f0-9]{32}", response["prediction_id"])
    assert response["predicted_at"].endswith("+00:00")
    assert response["decision_threshold"] == 0.2691360414028168
    assert response["alert"] == (response["failure_probability"] >= response["decision_threshold"])

    entrypoint = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    dashboard = AppTest.from_file(str(entrypoint), default_timeout=20).run()
    assert "API online" in badges(dashboard)
    for page in ("history", "monitoring", "registry", "analysis"):
        dashboard.switch_page(f"views/{page}.py").run()
        assert not dashboard.exception and not dashboard.warning and not dashboard.error, page
        assert "API online" in badges(dashboard), page
    dashboard.form_submit_button[0].click().run()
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
