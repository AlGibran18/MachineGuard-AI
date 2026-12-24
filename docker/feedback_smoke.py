"""Exercise simulated outcome feedback against the running prediction service."""

import argparse
import json
import os

import httpx

from smoke import SAMPLE_READING
from src.access_keys import client_headers


def verify(client: httpx.Client, records: list[dict]) -> None:
    history = client.get("/predictions", params={"limit": 100}).raise_for_status().json()
    by_id = {record["prediction_id"]: record for record in history["items"]}
    quality = client.get("/feedback/quality").raise_for_status().json()
    for record in records:
        assert by_id[record["prediction_id"]] == record
        groups = [group for group in quality["groups"] if (
            group["model_run_id"], group["model_version"], group["feedback_source"], group["decision_threshold"]
        ) == (record["model_run_id"], record["model_version"], "demo", record["decision_threshold"])]
        assert len(groups) == 1 and groups[0]["status"] == "evaluated"
        assert groups[0]["observations"] >= 2 and groups[0]["metrics"]["average_precision"] is not None


def record(client: httpx.Client) -> list[dict]:
    records = []
    for readings, actual in ((SAMPLE_READING, 1), ({**SAMPLE_READING, "machine_type": "L"}, 0)):
        prediction = client.post("/predict", json=readings).raise_for_status().json()
        route = f"/predictions/{prediction['prediction_id']}/feedback"
        label = {"actual_failure": actual, "feedback_source": "demo"}
        feedback = client.post(route, json=label).raise_for_status().json()
        assert feedback["readings"] == readings and feedback["actual_failure"] == actual
        assert feedback["model_run_id"] == prediction["model_run_id"]
        assert feedback["model_version"] == prediction.get("model_version")
        assert client.post(route, json=label).raise_for_status().json() == feedback
        assert client.post(route, json={**label, "actual_failure": 1 - actual}).status_code == 409
        records.append(feedback)
    verify(client, records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify"))
    parser.add_argument("evidence", nargs="?", type=json.loads)
    args = parser.parse_args()
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], headers=client_headers(), timeout=10) as client:
        if args.action == "record":
            print(json.dumps(record(client), sort_keys=True))
        else:
            verify(client, args.evidence)
            print("Prediction feedback and labeled quality survived the service transition.")


if __name__ == "__main__":
    main()
