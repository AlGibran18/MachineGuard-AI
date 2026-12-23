"""Prometheus metrics for the MachineGuard prediction API."""

from prometheus_client import CollectorRegistry, Counter, Histogram


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "machineguard_http_requests_total",
            "HTTP requests on MachineGuard readiness and prediction routes.",
            ("route", "status"),
            registry=self.registry,
        )
        self.duration = Histogram(
            "machineguard_http_request_duration_seconds",
            "Request duration up to response headers in seconds.",
            ("route", "status"),
            registry=self.registry,
        )
        self.alerts = Counter(
            "machineguard_prediction_alerts_total",
            "Successful predictions that met the failure alert threshold.",
            registry=self.registry,
        )
        # Expose the usual prediction statuses before the first request so scrapes have a counter baseline.
        for route in ("/predict", "/analyze"):
            for status in ("200", "422", "500"):
                self.requests.labels(route, status)

    def observe(self, route: str, status: int, seconds: float) -> None:
        self.requests.labels(route, str(status)).inc()
        self.duration.labels(route, str(status)).observe(seconds)
