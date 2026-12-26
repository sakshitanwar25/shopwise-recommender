from __future__ import annotations

import contextvars
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
from opentelemetry.trace import Status, StatusCode

logger = logging.getLogger(__name__)

_ACTIVE_TRACING: contextvars.ContextVar[TracingManager | None] = contextvars.ContextVar(
    "shopwise_active_tracing",
    default=None,
)


def get_active_tracing() -> TracingManager | None:
    """Return the active TracingManager bound to the current execution context, if any."""
    return _ACTIVE_TRACING.get()


class TracingManager:
    """Configurable OpenTelemetry tracing helper with safe OTLP / disabled fallback."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        service_name: str = "shopwise-recommender",
        service_version: str = "0.1.0",
        exporter_endpoint: str | None = None,
        sample_ratio: float = 1.0,
        custom_exporter: SpanExporter | None = None,
    ) -> None:
        self.enabled = enabled or custom_exporter is not None
        self.service_name = service_name
        self.exporter_endpoint = exporter_endpoint
        self._provider: TracerProvider | None = None
        self._tracer: trace.Tracer

        if not self.enabled:
            self._tracer = trace.NoOpTracer()
            return

        clamped_ratio = max(0.0, min(1.0, float(sample_ratio)))
        resource = Resource.create(
            {
                "service.name": service_name,
                "service.version": service_version,
            }
        )
        provider = TracerProvider(
            resource=resource,
            sampler=TraceIdRatioBased(clamped_ratio),
        )

        if custom_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(custom_exporter))
        elif exporter_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                exporter = OTLPSpanExporter(
                    endpoint=exporter_endpoint,
                    timeout=2.0,
                )
                provider.add_span_processor(
                    BatchSpanProcessor(
                        exporter,
                        export_timeout_millis=2000,
                        schedule_delay_millis=2000,
                    )
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("OTLP exporter setup failed (%s); spans stay local only", exc)

        self._provider = provider
        self._tracer = provider.get_tracer("shopwise.api", service_version)

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[trace.Span | None]:
        if not self.enabled:
            yield None
            return
        token = _ACTIVE_TRACING.set(self)
        try:
            with self._tracer.start_as_current_span(name) as span:
                if attributes:
                    for key, val in attributes.items():
                        if val is not None:
                            span.set_attribute(key, val)
                try:
                    yield span
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))
                    raise
        finally:
            _ACTIVE_TRACING.reset(token)

    def shutdown(self) -> None:
        if self._provider is not None:
            try:
                self._provider.shutdown()
            except (RuntimeError, ValueError, OSError) as exc:
                logger.debug("Ignoring tracer shutdown error: %s", exc)
            self._provider = None
