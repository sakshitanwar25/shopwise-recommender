from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.observability import ShopWiseMetrics, TracingManager


def test_metrics_isolation_and_no_high_cardinality_labels() -> None:
    metrics = ShopWiseMetrics()
    metrics.http_requests_total.labels(method="GET", route="/recommendations/{user_id}", status_class="2xx").inc()
    metrics.recommendation_requests_total.labels(endpoint="single", cold_start="false").inc()
    metrics.stage_duration_seconds.labels(stage="candidate_generation").observe(0.025)
    metrics.candidate_source_duration_seconds.labels(source="content_based").observe(0.004)
    metrics.candidate_source_count.labels(source="content_based").observe(200)
    metrics.ann_search_duration_seconds.labels(backend="faiss_hnsw").observe(0.002)
    metrics.refresh_runtime_gauges(model_ready=True, ann_ready=True)

    raw_bytes, content_type = metrics.render_latest()
    text = raw_bytes.decode("utf-8")
    assert "text/plain" in content_type
    assert "shopwise_http_requests_total" in text
    assert 'route="/recommendations/{user_id}"' in text
    assert "shopwise_model_ready 1.0" in text
    assert "shopwise_ann_index_ready 1.0" in text
    assert "user_id=" not in text
    assert "product_id=" not in text


def test_tracing_manager_in_memory_spans_and_noop() -> None:
    noop = TracingManager(enabled=False)
    with noop.start_span("noop_span") as span:
        assert span is None
    noop.shutdown()

    exporter = InMemorySpanExporter()
    tracing = TracingManager(
        enabled=True,
        service_name="shopwise-test",
        custom_exporter=exporter,
    )
    with (
        tracing.start_span("recommendation.request", attributes={"shopwise.k": 10}),
        tracing.start_span("ann.search", attributes={"ann.backend": "faiss_hnsw"}),
    ):
        pass

    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert "ann.search" in names
    assert "recommendation.request" in names
    tracing.shutdown()
