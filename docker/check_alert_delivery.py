"""Wait for Alertmanager to deliver an availability notification to the demo webhook."""

import argparse
import json
from time import monotonic, sleep

import httpx


def wait_for_notification(status: str, matching_alert: list[str] | None) -> list[str]:
    deadline = monotonic() + 45
    with httpx.Client(base_url="http://alert-webhook:8080", timeout=5) as webhook:
        while monotonic() < deadline:
            notifications = webhook.get("/notifications").raise_for_status().json()
            for notification in notifications:
                if notification["receiver"] != "machineguard-demo" or notification["status"] != status:
                    continue
                for alert in notification["alerts"]:
                    if alert["labels"] != {"alertname": "MachineGuardApiUnreachable", "severity": "critical"}:
                        continue
                    identity = [notification["group_key"], alert["fingerprint"], alert["starts_at"]]
                    if alert["status"] == status and (matching_alert is None or matching_alert == identity):
                        return identity
            sleep(1)
    raise RuntimeError(f"The demo webhook did not receive {status!r} for the expected API availability alert.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", choices=("firing", "resolved"))
    parser.add_argument("matching_alert", type=json.loads, nargs="?")
    args = parser.parse_args()
    print(json.dumps(wait_for_notification(args.status, args.matching_alert)))
