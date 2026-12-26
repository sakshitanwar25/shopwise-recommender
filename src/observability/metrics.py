from __future__ import annotations

import logging
import os
from typing import Any

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

logger = logging.getLogger(__name__)

HTTP_DURATION_BUCKETS = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
STAGE_DURATION_BUCKETS = (0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
CANDIDATE_COUNT_BUCKETS = (0, 1, 5, 10, 25, 50, 100, 200, 500)


class ShopWiseMetrics:
    """Bounded-cardinality Prometheus metric definitions bound to an isolated registry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry: CollectorRegistry = registry or CollectorRegistry()

        self.http_requests_total = Counter(
            "shopwise_http_requests_total",
            "Total HTTP requests processed by route template and status class.",
            labelnames=("method", "route", "status_class"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "shopwise_http_request_duration_seconds",
            "HTTP request latency in seconds by method and route template.",
            labelnames=("method", "route"),
            buckets=HTTP_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.http_requests_in_flight = Gauge(
            "shopwise_http_requests_in_flight",
            "Current in-flight HTTP requests by HTTP method.",
            labelnames=("method",),
            registry=self.registry,
        )
        self.recommendation_requests_total = Counter(
            "shopwise_recommendation_requests_total",
            "Total recommendation inference calls by endpoint mode and cold-start flag.",
            labelnames=("endpoint", "cold_start"),
            registry=self.registry,
        )
        self.stage_duration_seconds = Histogram(
            "shopwise_recommendation_stage_duration_seconds",
            "Latency of internal recommendation stages in seconds.",
            labelnames=("stage",),
            buckets=STAGE_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.candidate_source_duration_seconds = Histogram(
            "shopwise_candidate_source_duration_seconds",
            "Latency of individual Phase 5 candidate sources in seconds.",
            labelnames=("source",),
            buckets=STAGE_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.candidate_source_count = Histogram(
            "shopwise_candidate_source_count",
            "Number of candidates produced by each Phase 5 source.",
            labelnames=("source",),
            buckets=CANDIDATE_COUNT_BUCKETS,
            registry=self.registry,
        )
        self.ann_search_duration_seconds = Histogram(
            "shopwise_ann_search_duration_seconds",
            "Vector retrieval search duration in seconds by backend.",
            labelnames=("backend",),
            buckets=STAGE_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.model_ready = Gauge(
            "shopwise_model_ready",
            "1 if recommendation ModelService is ready to serve traffic, 0 otherwise.",
            registry=self.registry,
        )
        self.ann_index_ready = Gauge(
            "shopwise_ann_index_ready",
            "1 if ANN vector index is loaded and active, 0 otherwise.",
            registry=self.registry,
        )
        self.process_rss_bytes = Gauge(
            "shopwise_process_rss_bytes",
            "Resident set size memory of the API worker process in bytes.",
            registry=self.registry,
        )
        self.rate_limited_requests_total = Counter(
            "shopwise_rate_limited_requests_total",
            "Total HTTP requests rejected by rate limiting.",
            labelnames=("route",),
            registry=self.registry,
        )
        self.auth_failures_total = Counter(
            "shopwise_auth_failures_total",
            "Total authentication rejections by reason.",
            labelnames=("reason",),
            registry=self.registry,
        )

    def refresh_runtime_gauges(
        self,
        *,
        model_ready: bool | None = None,
        ann_ready: bool | None = None,
    ) -> None:
        if model_ready is not None:
            self.model_ready.set(1.0 if model_ready else 0.0)
        if ann_ready is not None:
            self.ann_index_ready.set(1.0 if ann_ready else 0.0)
        try:
            rss = float(psutil.Process(os.getpid()).memory_info().rss)
            self.process_rss_bytes.set(rss)
        except (psutil.Error, OSError) as exc:
            logger.debug("Unable to read process RSS bytes: %s", exc)

    def render_latest(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


_DEFAULT_METRICS: ShopWiseMetrics | None = None


def get_default_metrics() -> ShopWiseMetrics:
    """Return process-wide singleton ShopWiseMetrics without duplicate collector errors."""
    global _DEFAULT_METRICS
    if _DEFAULT_METRICS is None:
        _DEFAULT_METRICS = ShopWiseMetrics()
    return _DEFAULT_METRICS


def normalize_route_label(request: Any) -> str:
    """Resolve FastAPI/Starlette route template cleanly to avoid high-cardinality IDs."""
    route = request.scope.get("route")
    path_tmpl = getattr(route, "path", None)
    if isinstance(path_tmpl, str) and path_tmpl:
        return path_tmpl
    raw_path = str(getattr(request.url, "path", ""))
    if raw_path in {"/health", "/ready", "/metrics", "/docs", "/redoc", "/openapi.json"}:
        return raw_path
    return "/unmatched"
