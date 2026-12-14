"""Local demo receiver for Alertmanager delivery and recovery events."""

from collections import deque
from typing import Literal

from fastapi import FastAPI, Response
from pydantic import BaseModel, Field


class AlertLabels(BaseModel):
    alertname: str
    severity: str


class Alert(BaseModel):
    status: Literal["firing", "resolved"]
    labels: AlertLabels
    fingerprint: str = Field(min_length=1)
    starts_at: str = Field(alias="startsAt")


class Notification(BaseModel):
    receiver: str
    status: Literal["firing", "resolved"]
    group_key: str = Field(alias="groupKey")
    alerts: list[Alert] = Field(min_length=1)


notifications: deque[Notification] = deque(maxlen=50)
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/notifications", status_code=204)
async def receive(notification: Notification) -> Response:
    notifications.append(notification)
    print(notification.model_dump_json(), flush=True)
    return Response(status_code=204)


@app.get("/notifications", response_model_by_alias=False)
async def recent_notifications() -> list[Notification]:
    return list(notifications)
