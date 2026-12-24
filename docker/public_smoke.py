"""Check the guest key of a public dashboard against the running API."""

import json

from smoke import SAMPLE_READING
from src.access_keys import GUEST_KEY_FILE, client_headers
from src.dashboard import access, client as dashboard


def main() -> None:
    assert access.is_public() and not access.can_write()
    with dashboard.create_client() as client:
        assert client.headers["X-API-Key"] == client_headers(GUEST_KEY_FILE)["X-API-Key"] != client_headers()["X-API-Key"]
        before = dashboard.prediction_history(client, 1, 0, {"source": "manual"}).total
        result = dashboard.analyze(client, SAMPLE_READING, save=False)
        assert result.prediction.prediction_id is None and result.explanation is not None
        batch = {"observations": [SAMPLE_READING] * 100, "save": False}
        response = client.post("/analyze/batch", json=batch)
        assert response.status_code == 200 and not response.json()["saved"]
        refused = {
            "single": client.post("/analyze", json=SAMPLE_READING),
            "saved batch": client.post("/analyze/batch", json={**batch, "save": True}),
            "large batch": client.post("/analyze/batch", json={"observations": [SAMPLE_READING] * 101}),
            "predict": client.post("/predict", json=SAMPLE_READING),
            "feedback": client.post(f"/predictions/{'a' * 32}/feedback", json={"actual_failure": 1, "feedback_source": "demo"}),
        }
        statuses = {name: item.status_code for name, item in refused.items()}
        assert statuses == {"single": 403, "saved batch": 403, "large batch": 413, "predict": 403, "feedback": 403}
        assert dashboard.prediction_history(client, 1, 0, {"source": "manual"}).total == before
        # One visitor runs out of requests while the guest key still works for the others.
        try:
            for _ in range(access.VISITOR_REQUESTS_PER_MINUTE + 1):
                dashboard.machine_status(client)
        except dashboard.DashboardAPIError as error:
            assert "many requests" in str(error)
        else:
            raise AssertionError("The visitor limit did not apply.")
    print(json.dumps({"guest_refused": statuses, "visitor_limit": access.VISITOR_REQUESTS_PER_MINUTE}))


if __name__ == "__main__":
    main()
