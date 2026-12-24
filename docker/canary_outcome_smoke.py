"""Attach controlled, independent outcome labels to a balanced demo canary cohort."""

import hashlib
import json
import sys

import httpx

from src.access_keys import client_headers


def selected_ids(route: str, percentage: int):
    for index in range(1000):
        request_id = f"outcome-{percentage}-{route}-{index}"
        bucket = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "big") % 100
        if (bucket < percentage) == (route == "challenger"):
            yield request_id


def main(mode: str) -> None:
    if mode not in ("partial", "complete"):
        raise ValueError("Choose the partial or complete demo label cohort.")
    start, end = (0, 4) if mode == "partial" else (4, 24)
    with httpx.Client(base_url="http://127.0.0.1:8002", headers=client_headers(), timeout=20, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        rollout_id = health["rollout_id"]
        percentage = health["configured_percentage"]
        assert percentage in (10, 25, 50) and health["challenger_enabled"]
        for route_index, route in enumerate(("champion", "challenger")):
            identifiers = list(selected_ids(route, percentage))
            for index in range(start, end):
                label = index % 2
                offset = route_index * 24 + index
                temperature = {10: 335.0, 25: 336.0, 50: 337.0}[percentage]
                payload = {"machine_type": "L", "air_temperature_k": temperature, "process_temperature_k": temperature + 10,
                           "rotational_speed_rpm": 1500, "torque_nm": 5.2 + offset / 1000 + 80 * label, "tool_wear_min": 5}
                prediction = client.post("/predict", json=payload, headers={"X-Request-ID": identifiers[index]}).raise_for_status().json()
                assert prediction["rollout_id"] == rollout_id and prediction["assigned_route"] == prediction["served_route"] == route
                result = client.post(f"/predictions/{prediction['canary_event_id']}/feedback",
                                     json={"actual_failure": label, "feedback_source": "demo"}).raise_for_status().json()
                assert result["actual_failure"] == label
        history = client.get(f"/rollouts/{rollout_id}/predictions", params={"limit": 100}).raise_for_status().json()
        assert history["total"] == end * 2 and all(row["actual_failure"] in (0, 1) for row in history["items"])
        print(json.dumps({"mode": mode, "rollout_id": rollout_id, "labeled": history["total"]}))


if __name__ == "__main__":
    main(sys.argv[1])
