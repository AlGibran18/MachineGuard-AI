"""Protect the MachineGuard APIs with keys, request limits, and a body size limit."""

import ipaddress
import logging
import math
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.access_keys import KEY_HEADER, KEYS_FILE, KeyRecord, digest, read_keys


RATE_LIMIT = "MACHINEGUARD_REQUESTS_PER_MINUTE"
DEFAULT_REQUESTS_PER_MINUTE = 600
MAX_BODY_BYTES = 16 * 1024
# One batch replaces up to 500 requests, so it needs a larger body and uses more of the limit.
BATCH_PATH = "/analyze/batch"
MAX_BATCH_BYTES = 256 * 1024
BATCH_COST = 10
# Guest keys belong to public visitors. They can request results but never store them.
GUEST_PATHS = ("/analyze", BATCH_PATH)
MAX_TRACKED_CLIENTS = 10_000
# Health checks and Prometheus scrapes work without a key. They return no readings or predictions.
OPEN_PATHS = ("/health", "/metrics")
READ_METHODS = ("GET", "HEAD")
REASONS = ("invalid_key", "forbidden", "rate_limited", "too_large", "keys_unavailable")

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Rejection:
    status: int
    reason: str
    detail: str
    headers: dict[str, str] = field(default_factory=dict)


INVALID_KEY = Rejection(401, "invalid_key", f"A valid {KEY_HEADER} header is required.", {"WWW-Authenticate": "ApiKey"})
FORBIDDEN = Rejection(403, "forbidden", "This key can only read. Use an operator key.")
GUEST_FORBIDDEN = Rejection(403, "forbidden", "A guest key cannot change stored data.")
KEYS_UNAVAILABLE = Rejection(503, "keys_unavailable", "API keys are temporarily unavailable.")
# The rest of the oversized body is never read, so the connection cannot be reused.
TOO_LARGE = Rejection(413, "too_large", "The request body is too large.", {"Connection": "close"})


class KeyStore:
    """Look up keys by digest and reload the file when it changes, so rotation needs no restart."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.signature: tuple[int, ...] | None = None
        self.keys: dict[str, KeyRecord] | None = None
        self.refresh()
        if self.keys is None:
            raise RuntimeError(f"Could not read the API keys in {path}. Create a key before starting the API.")

    def refresh(self) -> None:
        """Load a changed file. An unreadable file removes all keys, so access never stays open by mistake."""
        try:
            status = self.path.stat()
            signature = (status.st_ino, status.st_mtime_ns, status.st_size)
            if signature == self.signature:
                return
            self.signature, self.keys = signature, None
            self.keys = {record.sha256: record for record in read_keys(self.path)}
        except (OSError, ValueError) as error:
            if self.keys is not None or self.signature is not None:
                logger.error("The API key file could not be read (%s).", type(error).__name__)
            if isinstance(error, OSError):
                self.signature = None
            self.keys = None


class RateLimiter:
    """Give every client a token bucket that holds one minute of requests."""

    def __init__(self, requests_per_minute: int, clock: Callable[[], float] = monotonic) -> None:
        self.default, self.clock = requests_per_minute, clock
        self.buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def wait(self, client: str, limit: int | None = None, cost: int = 1) -> float:
        """Use the cost of one request and return zero, or return the seconds until the request is allowed."""
        limit, now = limit or self.default, self.clock()
        cost = min(cost, limit)
        tokens, updated = self.buckets.pop(client, (float(limit), now))
        tokens = min(limit, tokens + (now - updated) * limit / 60)
        allowed = tokens >= cost
        self.buckets[client] = (tokens - cost * allowed, now)
        if len(self.buckets) > MAX_TRACKED_CLIENTS:
            self.buckets.popitem(last=False)
        return 0.0 if allowed else (cost - tokens) * 60 / limit


def client_address(scope: Scope) -> str:
    return network_address(scope["client"][0] if scope.get("client") else "unknown")


def network_address(host: str) -> str:
    """Return the address that identifies a client. IPv6 clients share the limit of their /64 network."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    return str(ipaddress.ip_network((address, 64), strict=False)) if address.version == 6 else host


class AccessPolicy:
    def __init__(self, keys_file: Path | None = None, requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE) -> None:
        self.store = KeyStore(keys_file) if keys_file else None
        self.limiter = RateLimiter(requests_per_minute)

    @classmethod
    def from_environment(cls) -> "AccessPolicy":
        keys_file, limit = os.getenv(KEYS_FILE), os.getenv(RATE_LIMIT) or str(DEFAULT_REQUESTS_PER_MINUTE)
        if not (limit.isascii() and limit.isdigit() and int(limit)):
            raise RuntimeError(f"Set {RATE_LIMIT} to a whole number above zero.")
        policy = cls(Path(keys_file) if keys_file else None, int(limit))
        if policy.store is None:
            logger.warning("API keys are off. Keep this API on a trusted network.")
        return policy

    def check(self, scope: Scope, guest_paths: tuple[str, ...] = ()) -> tuple[Rejection | None, str]:
        """Return the rejection, if any, and the client name for the log."""
        client, limit, denied = client_address(scope), None, None
        if self.store is not None:
            self.store.refresh()
            if self.store.keys is None:
                return KEYS_UNAVAILABLE, client
            header = KEY_HEADER.lower().encode()
            sent = next((value for name, value in scope["headers"] if name == header), None)
            record = None if sent is None else self.store.keys.get(digest(sent))
            if record is None:
                denied = INVALID_KEY
            else:
                # The prefix keeps key names and addresses in separate buckets.
                client, limit = f"key {record.name}", record.requests_per_minute
                changes = scope["method"] not in READ_METHODS
                if record.role == "viewer" and changes:
                    denied = FORBIDDEN
                elif record.role == "guest":
                    scope.setdefault("state", {})["guest"] = True
                    if changes and scope["path"] not in guest_paths:
                        denied = GUEST_FORBIDDEN
        # Rejected keys also use up requests, which slows down guessing.
        wait = self.limiter.wait(client, limit, BATCH_COST if scope["path"] == BATCH_PATH else 1)
        if wait:
            return Rejection(429, "rate_limited", "Too many requests. Try again later.",
                             {"Retry-After": str(math.ceil(wait))}), client
        return denied, client


async def read_body(scope: Scope, receive: Receive) -> list[Message] | None:
    """Read the whole body, or return nothing as soon as it is too large. The declared size is optional."""
    limit = MAX_BATCH_BYTES if scope["path"] == BATCH_PATH else MAX_BODY_BYTES
    declared = next((value for name, value in scope["headers"] if name == b"content-length"), b"0")
    if declared.isdigit() and int(declared) > limit:
        return None
    messages, size, more = [], 0, True
    while more:
        message = await receive()
        messages.append(message)
        size += len(message.get("body", b""))
        if size > limit:
            return None
        more = message["type"] == "http.request" and message.get("more_body", False)
    return messages


class SecurityMiddleware:
    """Check every request before the application reads its body. The policy is loaded at startup."""

    def __init__(
        self, app: ASGIApp, on_reject: Callable[[Scope, str], None] | None = None, guest_paths: tuple[str, ...] = (),
    ) -> None:
        self.app, self.on_reject, self.guest_paths = app, on_reject, guest_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in OPEN_PATHS:
            await self.app(scope, receive, send)
            return
        policy: AccessPolicy = scope["app"].state.security
        rejection, client = policy.check(scope, self.guest_paths)
        messages = None
        if rejection is None:
            messages = await read_body(scope, receive)
            rejection = TOO_LARGE if messages is None else None
        if rejection is not None:
            # The path is quoted because a client can put line breaks in it.
            logger.warning("Rejected %s %.200r from %s: %s", scope["method"], scope["path"], client, rejection.reason)
            if self.on_reject is not None:
                self.on_reject(scope, rejection.reason)
            await JSONResponse({"detail": rejection.detail}, rejection.status, rejection.headers)(scope, receive, send)
            return
        if policy.store is not None and scope["method"] not in READ_METHODS:
            logger.info("Accepted %s %.200r from %s", scope["method"], scope["path"], client)

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)
