from __future__ import annotations

import time

from fastapi import Request, Response
from opentelemetry.trace import Status, StatusCode
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.observability.metrics import ShopWiseMetrics, normalize_route_label
from src.observability.tracing import TracingManager


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Records Prometheus HTTP metrics and optional OpenTelemetry spans without high-cardinality labels."""

    def __init__(
        self,
        app: object,
        *,
        metrics: ShopWiseMetrics,
        tracing: TracingManager,
        excluded_paths: set[str] | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.metrics = metrics
        self.tracing = tracing
        self.excluded_paths = excluded_paths or {"/metrics"}

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        path = request.url.path
        if path in self.excluded_paths:
            return await call_next(request)

        method = request.method.upper()
        self.metrics.http_requests_in_flight.labels(method=method).inc()
        t0 = time.perf_counter()
        status_code = 500
        try:
            with self.tracing.start_span(
                f"http {method}",
                attributes={
                    "http.method": method,
                    "http.target_path": path,
                    "shopwise.request_id": getattr(request.state, "request_id", None),
                },
            ) as span:
                response = await call_next(request)
                status_code = response.status_code
                if span is not None:
                    span.set_attribute("http.status_code", status_code)
                    span.set_attribute("http.route", normalize_route_label(request))
                    if status_code >= 500:
                        span.set_status(Status(StatusCode.ERROR, f"http_{status_code}"))
            return response
        finally:
            elapsed_s = time.perf_counter() - t0
            route_label = normalize_route_label(request)
            status_class = f"{status_code // 100}xx"
            self.metrics.http_requests_in_flight.labels(method=method).dec()
            self.metrics.http_requests_total.labels(
                method=method,
                route=route_label,
                status_class=status_class,
            ).inc()
            self.metrics.http_request_duration_seconds.labels(
                method=method,
                route=route_label,
            ).observe(elapsed_s)
