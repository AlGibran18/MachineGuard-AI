"""Check rejected requests against the running API. Keys arrive on standard input."""

import json
import os
import sys
from time import monotonic, sleep

import httpx

from smoke import SAMPLE_READING
from src.access_keys import KEY_HEADER


def check_limits(client: httpx.Client, viewer: str, limited: str) -> None:
    read, write = {KEY_HEADER: viewer}, {KEY_HEADER: limited}
    assert client.get("/predictions").status_code == client.post("/predict", json=SAMPLE_READING).status_code == 401
    assert client.get("/predictions", headers={KEY_HEADER: "mg_wrong"}).status_code == 401
    assert client.get("/health").status_code == client.get("/metrics").status_code == 200
    assert client.get("/predictions", headers=read).status_code == 200
    assert client.post("/predict", json=SAMPLE_READING, headers=read).status_code == 403

    for body in (b"x" * 20_000, (b"x" * 5_000 for _ in range(4))):
        # The second body has no declared size, so the API must count the bytes itself.
        assert client.post("/predict", content=body, headers=write).status_code == 413
    statuses = [client.post("/predict", json=SAMPLE_READING, headers=write) for _ in range(4)]
    assert [item.status_code for item in statuses] == [200, 200, 200, 429]
    assert 1 <= int(statuses[-1].headers["Retry-After"]) <= 12

    # Prometheus must see every rejection.
    expected = {"invalid_key": 3.0, "forbidden": 1.0, "too_large": 2.0, "rate_limited": 1.0, "keys_unavailable": 0.0}
    values, deadline = {}, monotonic() + 30
    with httpx.Client(base_url="http://prometheus:9090", timeout=5) as prometheus:
        while values != expected and monotonic() < deadline:
            sleep(1)
            result = prometheus.get("/api/v1/query", params={"query": "machineguard_http_rejections_total"}).json()
            values = {item["metric"]["reason"]: float(item["value"][1]) for item in result["data"]["result"]}
    assert values == expected, values
    print(json.dumps({"rejections": values}))


def main(mode: str) -> None:
    keys = sys.stdin.read().split()
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], timeout=10) as client:
        if mode == "limits":
            check_limits(client, *keys)
        else:
            assert client.get("/predictions", headers={KEY_HEADER: keys[0]}).status_code == 401


if __name__ == "__main__":
    main(sys.argv[1])
