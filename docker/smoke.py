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


def main() -> None:
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], timeout=10.0) as client:
        health = client.get("/health").raise_for_status().json()
        response = client.post("/predict", json=SAMPLE_READING).raise_for_status().json()
    assert health["status"] == "ready" and health["model_run_id"] == response["model_run_id"]
    assert health.get("model_version") == response.get("model_version")
    assert re.fullmatch(r"[a-f0-9]{32}", response["prediction_id"])
    assert response["predicted_at"].endswith("+00:00")
    assert response["decision_threshold"] == 0.2691360414028168
    assert response["alert"] == (response["failure_probability"] >= response["decision_threshold"])

    entrypoint = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    dashboard = AppTest.from_file(str(entrypoint), default_timeout=20).run()
    assert not dashboard.exception and dashboard.success[0].value == "Prediction API ready"
    dashboard.form_submit_button[0].click().run()
    assert not dashboard.exception
    assert [item.value for item in dashboard.metric] == [
        f"{response['failure_probability']:.4%}", f"{response['decision_threshold']:.4%}",
    ]
    assert dashboard.code[0].value == response["model_run_id"]
    if response.get("model_version") is not None:
        assert f"Registry model version {response['model_version']}" in [caption.value for caption in dashboard.caption]
    expected = "Failure alert" if response["alert"] else "No failure alert"
    messages = dashboard.warning if response["alert"] else dashboard.success
    assert expected in [message.value for message in messages]
    print(json.dumps({key: value for key, value in response.items() if key not in ("prediction_id", "predicted_at")}, sort_keys=True))


if __name__ == "__main__":
    main()
