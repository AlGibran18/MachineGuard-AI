"""Wait for the API availability alert to reach a state in the Compose smoke test."""

import argparse
from time import monotonic, sleep

import httpx


def wait_for_alert_state(expected: str) -> None:
    deadline = monotonic() + 75
    observed = None
    with httpx.Client(base_url="http://prometheus:9090", timeout=5) as prometheus:
        while monotonic() < deadline:
            response = prometheus.get("/api/v1/rules", params={"type": "alert"}).raise_for_status().json()
            rules = {
                rule["name"]: rule
                for group in response["data"]["groups"]
                if group["name"] == "machineguard-api"
                for rule in group["rules"]
            }
            availability = rules["MachineGuardApiUnreachable"]
            server_errors = rules["MachineGuardPredictionServerErrors"]
            for rule in (availability, server_errors):
                if rule["health"] == "err":
                    raise RuntimeError(f"{rule['name']}: {rule['lastError']}")
            if server_errors["state"] != "inactive":
                raise RuntimeError("The prediction server error alert became active during the API availability demo.")

            observed = availability["state"]
            if observed == expected and all(rule["health"] == "ok" for rule in (availability, server_errors)):
                print(f"MachineGuardApiUnreachable: {observed}")
                return
            sleep(1)
    raise RuntimeError(f"Expected API availability alert state {expected!r}, last observed {observed!r}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("inactive", "pending", "firing"))
    wait_for_alert_state(parser.parse_args().state)
