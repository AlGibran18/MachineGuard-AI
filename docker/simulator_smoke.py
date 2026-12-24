"""Check that the running simulator reaches the API, the history, and the dashboard."""

import json
import os
from pathlib import Path
from time import monotonic, sleep

import httpx
from streamlit.testing.v1 import AppTest

from src.access_keys import client_headers


EXPECTED = ["Normal-01", "Normal-02", "Overheating-01", "Tool-wear-01"]
READINGS = 3


def main() -> None:
    machines, deadline = [], monotonic() + 60
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], headers=client_headers(), timeout=10.0) as client:
        while len(machines) < len(EXPECTED) or min(len(item["trend"]) for item in machines) < READINGS:
            assert monotonic() < deadline, [(item["machine_id"], len(item["trend"])) for item in machines]
            sleep(1)
            machines = client.get("/machines").raise_for_status().json()
        history = client.get("/predictions", params={"source": "simulator", "limit": 100}).raise_for_status().json()
    assert [item["machine_id"] for item in machines] == EXPECTED
    assert history["total"] >= len(EXPECTED) * READINGS
    assert {(item["source"], item["actual_failure"]) for item in history["items"]} == {("simulator", None)}

    entrypoint = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    dashboard = AppTest.from_file(str(entrypoint), default_timeout=20).run()
    assert "Simulated data" in dashboard.info[0].value
    dashboard.switch_page("views/machines.py").run()
    assert not dashboard.exception and not dashboard.warning
    assert dashboard.metric[0].value == f"{len(EXPECTED)} of {len(EXPECTED)}"
    assert len(dashboard.get("vega_lite_chart")) == len(EXPECTED)
    print(json.dumps({"simulated_machines": len(machines), "simulated_predictions": history["total"]}))


if __name__ == "__main__":
    main()
