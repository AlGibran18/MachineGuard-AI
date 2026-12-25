"""Check the hosted demo in this process: startup, guest limits, live machines, and recovery."""

import gc
import json
import os
import resource
from pathlib import Path
from time import monotonic, sleep

import httpx
from streamlit.testing.v1 import AppTest

from src.access_keys import GUEST_KEY_FILE, client_headers
from src.hosted import HostedDemo


DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "dashboard"
READING = {
    "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
    "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192,
}


def open_app() -> AppTest:
    app = AppTest.from_file(str(DASHBOARD / "streamlit_app.py"), default_timeout=900).run()
    assert not app.exception and not app.error, [item.value for item in (*app.exception, *app.error)]
    return app


def main() -> None:
    started = monotonic()
    app = open_app()
    startup = round(monotonic() - started)
    captions = " ".join(item.value for item in app.caption)
    assert "Guest mode" in captions and "Prediction API ready" in captions
    assert not any(button.label == "Owner sign in" for button in app.button)

    url = os.environ["MACHINEGUARD_API_URL"]
    assert url.startswith("http://127.0.0.1:") and "MACHINEGUARD_API_KEY_FILE" not in os.environ
    with httpx.Client(base_url=url, headers=client_headers(GUEST_KEY_FILE), timeout=30) as client:
        result = client.post("/analyze", params={"save": False}, json=READING).raise_for_status().json()
        assert result["prediction"].get("prediction_id") is None
        assert result["explanation"] is not None and result["anomaly"] is not None
        refused = [client.post("/analyze", json=READING).status_code, client.post("/predict", json=READING).status_code,
                   httpx.get(f"{url}/predictions").status_code]
        assert refused == [403, 403, 401]
        deadline = monotonic() + 60
        while len(client.get("/machines").raise_for_status().json()) < 4:
            assert monotonic() < deadline, "The simulator sent no readings."
            sleep(1)
        history = client.get("/predictions").raise_for_status().json()
        assert {item["source"] for item in history["items"]} == {"simulator"}

    for page in ("analysis", "batch", "machines", "history", "monitoring", "registry"):
        app.switch_page(f"views/{page}.py").run()
        assert not app.exception and not app.error, (page, [item.value for item in (*app.exception, *app.error)])

    # A second visitor uses the same services. A stopped API comes back on the next visit.
    assert open_app() and os.environ["MACHINEGUARD_API_URL"] == url
    demo = next(item for item in gc.get_objects() if isinstance(item, HostedDemo))
    demo.processes[0].kill()
    demo.processes[0].wait()
    open_app()
    assert os.environ["MACHINEGUARD_API_URL"] != url
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"]) as client:
        assert client.get("/health").status_code == 200
    print(json.dumps({"startup_seconds": startup, "largest_process_mb": round(resource.getrusage(
        resource.RUSAGE_CHILDREN).ru_maxrss / 1024), "refused": refused}))


if __name__ == "__main__":
    main()
