# Phase 8 Observability: Prometheus Monitoring & OpenTelemetry Tracing

## 1. Metrics Design (`src/observability/metrics.py`)
`ShopWiseMetrics` registers bounded-cardinality Prometheus metrics against an explicit `CollectorRegistry` (defaulting to a singleton instance in `get_default_metrics()`, with isolated registries supported for tests to prevent duplicate collector errors across multiple `create_app()` calls):

| Metric | Type | Labels | Purpose |
| :--- | :--- | :--- | :--- |
| `shopwise_http_requests_total` | Counter | `method`, `route`, `status_class` | Request counts per FastAPI route template |
| `shopwise_http_request_duration_seconds` | Histogram | `method`, `route` | HTTP latency distribution |
| `shopwise_http_requests_in_flight` | Gauge | `method` | Concurrent in-flight HTTP requests |
| `shopwise_recommendation_requests_total` | Counter | `endpoint`, `cold_start` | Inference calls (`single`/`batch`, `true`/`false`/`mixed`) |
| `shopwise_recommendation_stage_duration_seconds` | Histogram | `stage` | Latency of `candidate_generation`, `feature_extraction`, `ranking`, `total`, `batch` |
| `shopwise_ann_search_duration_seconds` | Histogram | `backend` | Content similarity retrieval latency (`faiss_hnsw` / `exact_matrix`) |
| `shopwise_model_ready` | Gauge | — | Readiness state (`1.0` when ready, `0.0` otherwise) |
| `shopwise_ann_index_ready` | Gauge | — | Whether persisted ANN index is active (`1.0`/`0.0`) |
| `shopwise_process_rss_bytes` | Gauge | — | Process RSS memory in bytes (`psutil`) |
| `shopwise_rate_limited_requests_total` | Counter | `route` | Count of `429` rejections |
| `shopwise_auth_failures_total` | Counter | `reason` | Count of `401` rejections (`missing_key`, `invalid_key`) |

### Cardinality & Self-Instrumentation Safeguards
- **Never** include `user_id` or `product_id` in metric labels; routes are normalized via `normalize_route_label()` to FastAPI templates (`/recommendations/{user_id}`, `/products/{product_id}/similar`) or `/unmatched`.
- `ObservabilityMiddleware` excludes `/metrics` from HTTP request counters and histograms so Prometheus scrapes do not self-instrument.

---

## 2. OpenTelemetry Tracing (`src/observability/tracing.py`)
`TracingManager` configures distributed tracing with:
- `SHOPWISE_OTEL_ENABLED` (`false` by default — uses zero-overhead `trace.NoOpTracer()`)
- `SHOPWISE_OTEL_EXPORTER_ENDPOINT` (optional OTLP/HTTP collector URL, `2.0s` export timeout so unreachable collectors never block API startup or inference)
- `SHOPWISE_OTEL_SAMPLE_RATIO` (`1.0` default, clamped to `[0.0, 1.0]`)

Key emitted spans:
- `http <METHOD>` (attributes: `http.method`, `http.route`, `http.status_code`, `shopwise.request_id`)
- `recommendation.recommend_for_user` (attributes: `shopwise.k`, `shopwise.has_category_filter`)
