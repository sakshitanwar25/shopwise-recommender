from __future__ import annotations

import hmac
import threading
import time
from collections import deque

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.api.config import ApiSettings
from src.api.schemas.common import ErrorResponse
from src.observability.metrics import ShopWiseMetrics, normalize_route_label

PUBLIC_EXEMPT_PATHS = {
    "/health",
    "/ready",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
}


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-worker sliding-window rate limiter.

    Note: State is local to a single worker process. For horizontally scaled or
    multi-worker deployments, enforce shared limits at an API gateway or Redis.
    """

    def __init__(self, *, limit: int, window_seconds: int = 60, max_keys: int = 10_000) -> None:
        self.limit = max(1, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(100, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        ts = now if now is not None else time.monotonic()
        cutoff = ts - float(self.window_seconds)

        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self.max_keys:
                self._evict_expired(cutoff)
                if len(self._buckets) >= self.max_keys:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)

            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (ts - bucket[0])) + 1)
                return False, retry_after

            bucket.append(ts)
            return True, 0

    def _evict_expired(self, cutoff: float) -> None:
        stale = [
            k
            for k, q in self._buckets.items()
            if not q or q[-1] <= cutoff
        ]
        for k in stale:
            self._buckets.pop(k, None)


def _error_json(
    *,
    status_code: int,
    error_code: str,
    message: str,
    request: Request,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    payload = ErrorResponse(error=error_code, message=message, request_id=req_id)
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers=extra_headers,
    )


def _apply_security_headers(response: Response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Cache-Control", "no-store")


class SecurityMiddleware(BaseHTTPMiddleware):
    """Enforces security headers, request body limits, optional API key auth, and rate limiting."""

    def __init__(
        self,
        app: object,
        *,
        settings: ApiSettings,
        metrics: ShopWiseMetrics | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.settings = settings
        self.metrics = metrics
        self.limiter: SlidingWindowRateLimiter | None = (
            SlidingWindowRateLimiter(
                limit=settings.rate_limit_per_minute,
                window_seconds=settings.rate_limit_window_seconds,
            )
            if settings.rate_limit_enabled
            else None
        )

    def _client_identifier(self, request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            client_ip = forwarded.split(",", 1)[0].strip() or "unknown"
        elif request.client is not None and request.client.host:
            client_ip = request.client.host
        else:
            client_ip = "unknown"
        return client_ip

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        path = request.url.path

        # 1. Request size validation (fast reject via Content-Length; also bounds unknown lengths)
        content_len_raw = request.headers.get("Content-Length")
        if content_len_raw is not None:
            try:
                content_len = int(content_len_raw)
            except ValueError:
                resp = _error_json(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="invalid_content_length",
                    message="Invalid Content-Length header.",
                    request=request,
                )
                _apply_security_headers(resp)
                return resp
            if content_len > self.settings.max_request_body_bytes:
                resp = _error_json(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    error_code="payload_too_large",
                    message=f"Request body exceeds maximum allowed size of {self.settings.max_request_body_bytes} bytes.",
                    request=request,
                )
                _apply_security_headers(resp)
                return resp

        if request.method.upper() in {"POST", "PUT", "PATCH"}:
            body = await request.body()
            if len(body) > self.settings.max_request_body_bytes:
                resp = _error_json(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    error_code="payload_too_large",
                    message=f"Request body exceeds maximum allowed size of {self.settings.max_request_body_bytes} bytes.",
                    request=request,
                )
                _apply_security_headers(resp)
                return resp

        # 2. Optional constant-time API key authentication for protected routes
        if self.settings.api_auth_enabled and path not in PUBLIC_EXEMPT_PATHS:
            expected_key = self.settings.api_key or ""
            provided_key = request.headers.get(self.settings.api_key_header, "")
            if not expected_key or not provided_key or not hmac.compare_digest(provided_key, expected_key):
                if self.metrics is not None:
                    reason = "missing_key" if not provided_key else "invalid_key"
                    self.metrics.auth_failures_total.labels(reason=reason).inc()
                resp = _error_json(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    error_code="unauthorized",
                    message="Valid API credentials are required for this endpoint.",
                    request=request,
                    extra_headers={"WWW-Authenticate": "ApiKey"},
                )
                _apply_security_headers(resp)
                return resp

        # 3. Optional per-worker sliding-window rate limiting
        if self.limiter is not None and path not in {"/health", "/ready", "/metrics"}:
            allowed, retry_after = self.limiter.allow(self._client_identifier(request))
            if not allowed:
                if self.metrics is not None:
                    self.metrics.rate_limited_requests_total.labels(
                        route=normalize_route_label(request)
                    ).inc()
                resp = _error_json(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    error_code="rate_limited",
                    message="Rate limit exceeded. Please retry later.",
                    request=request,
                    extra_headers={"Retry-After": str(retry_after)},
                )
                _apply_security_headers(resp)
                return resp

        response = await call_next(request)
        _apply_security_headers(response)
        return response
