"""API security controls: authentication, RBAC, path allowlisting, size limits, and rate limiting."""

from __future__ import annotations

import hmac
import json
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from devgraph.observability import request_id_var, trace_id_var

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

ROLE_HIERARCHY: dict[str, int] = {
    "reader": 1,
    "ingestor": 2,
    "admin": 3,
}


def validate_repo_id(repo_id: str) -> str:
    if not REPO_ID_RE.match(repo_id):
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid repo_id. Must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ "
                "(no spaces, slashes, or path traversal)."
            ),
        )
    return repo_id


def validate_repo_path(repo_path: str | Path, allowed_roots: list[Path]) -> Path:
    if not allowed_roots:
        raise HTTPException(
            status_code=403,
            detail="Raw filesystem ingestion is disabled: no allowed_repo_roots are configured.",
        )
    raw = Path(repo_path)
    try:
        resolved = raw.resolve(strict=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Repository not found: {repo_path}") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid repository path: {repo_path}") from exc

    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail=f"Repository path is not a directory: {repo_path}")

    for root in allowed_roots:
        try:
            root_resolved = root.resolve()
        except OSError:
            continue
        if resolved == root_resolved or resolved.is_relative_to(root_resolved):
            return resolved

    raise HTTPException(
        status_code=403,
        detail=f"Repository path '{repo_path}' is outside allowed_repo_roots.",
    )


def parse_api_keys(raw: str | dict[str, str] | None) -> dict[str, str]:
    """Parse API key definitions from dict, JSON string, or comma-separated 'key:role'."""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(k): str(v).lower() for k, v in raw.items() if k}

    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        return {str(k): str(v).lower() for k, v in parsed.items() if k}

    out: dict[str, str] = {}
    for entry in text.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            key, role = entry.rsplit(":", 1)
            out[key.strip()] = role.strip().lower() or "admin"
        else:
            out[entry] = "admin"
    return out


def extract_bearer_or_api_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    x_key = request.headers.get("x-api-key", "").strip()
    return x_key or None


def authorize_request(
    request: Request,
    auth_enabled: bool,
    configured_keys: dict[str, str],
    required_role: str = "reader",
) -> str:
    """Authenticate and authorize an HTTP request; returns the matched role."""
    if not auth_enabled:
        return "admin"

    if not configured_keys:
        raise HTTPException(
            status_code=503,
            detail="Authentication is enabled but no API keys are configured.",
        )

    presented = extract_bearer_or_api_key(request)
    if not presented:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    matched_role: str | None = None
    for valid_key, role in configured_keys.items():
        if hmac.compare_digest(presented.encode("utf-8"), valid_key.encode("utf-8")):
            matched_role = role

    if matched_role is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if ROLE_HIERARCHY.get(matched_role, 0) < ROLE_HIERARCHY.get(required_role, 1):
        raise HTTPException(
            status_code=403,
            detail=f"Insufficient permissions: '{required_role}' role required.",
        )
    return matched_role


class MaxBodySizeMiddleware:
    """Pure ASGI middleware enforcing a strict request body byte limit (HTTP 413)."""

    def __init__(self, app: ASGIApp, max_bytes: int = 1_048_576) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_len_raw = headers.get(b"content-length")
        if content_len_raw is not None:
            try:
                if int(content_len_raw) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds limit of {self.max_bytes} bytes."},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > self.max_bytes:
                    raise _PayloadTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _PayloadTooLargeError:
            resp = JSONResponse(
                status_code=413,
                content={"detail": f"Request body exceeds limit of {self.max_bytes} bytes."},
            )
            await resp(scope, receive, send)


class _PayloadTooLargeError(Exception):
    pass


class SlidingWindowRateLimitMiddleware(BaseHTTPMiddleware):
    """Thread-safe sliding-window rate limiter keyed by client IP and credential prefix."""

    def __init__(
        self,
        app: ASGIApp,
        max_requests: int = 60,
        window_seconds: int = 60,
        exempt_paths: tuple[str, ...] = ("/health/live", "/health/ready"),
    ) -> None:
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.exempt_paths = exempt_paths
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: Callable[..., Any]):
        if self.max_requests <= 0 or request.url.path in self.exempt_paths:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        cred = extract_bearer_or_api_key(request)
        bucket_key = f"{client_ip}:{cred[:6] if cred else 'anon'}"
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            q = self._buckets[bucket_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again later."},
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(self.max_requests),
                        "X-RateLimit-Remaining": "0",
                    },
                )
            q.append(now)
            remaining = max(0, self.max_requests - len(q))

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response


class SecurityAndCorrelationMiddleware(BaseHTTPMiddleware):
    """Attach request/trace correlation IDs and defensive HTTP security headers."""

    async def dispatch(self, request: Request, call_next: Callable[..., Any]):
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        tr_id = request.headers.get("x-trace-id") or uuid.uuid4().hex
        t_req = request_id_var.set(req_id)
        t_tr = trace_id_var.set(tr_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Trace-ID"] = tr_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response
        finally:
            request_id_var.reset(t_req)
            trace_id_var.reset(t_tr)
