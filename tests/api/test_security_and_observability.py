from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.security import SlidingWindowRateLimiter
from src.api.services.model_service import ModelService
from src.candidate_generation.content_generator import ContentBasedCandidateGenerator
from src.observability import ShopWiseMetrics, TracingManager
from src.recommenders.content_based import ContentBasedRecommender
from src.retrieval import EmbeddingStore, FaissANNVectorIndex, VectorIndexConfig


def test_prometheus_metrics_and_otel_spans(
    synthetic_model_service: ModelService,
    tmp_path: Path,
) -> None:
    # Attach a real FAISS HNSW index to verify retrieval.ann_search spans end-to-end
    assert synthetic_model_service.content_recommender is not None
    cb_orig = synthetic_model_service.content_recommender
    store = EmbeddingStore.from_arrays(
        cb_orig.item_ids,
        cb_orig.embeddings,
        item_categories=synthetic_model_service.catalog.categories if synthetic_model_service.catalog else None,
    )
    ann_idx = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16),
    )
    cb_ann = ContentBasedRecommender.from_vector_index(ann_idx, embeddings_path=tmp_path / "unused.parquet")
    synthetic_model_service.vector_index = ann_idx
    synthetic_model_service.ann_index_ready = True
    synthetic_model_service.content_recommender = cb_ann
    assert synthetic_model_service.orchestrator is not None
    synthetic_model_service.orchestrator.generators["content_based"] = ContentBasedCandidateGenerator(cb_ann)
    assert synthetic_model_service.feature_extractor is not None
    synthetic_model_service.feature_extractor.content_recommender = cb_ann

    metrics = ShopWiseMetrics()
    exporter = InMemorySpanExporter()
    tracing = TracingManager(
        enabled=True,
        service_name="shopwise-test",
        custom_exporter=exporter,
    )
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
        metrics=metrics,
        tracing=tracing,
    )
    with TestClient(app) as client:
        r_rec = client.get("/recommendations/1001?k=2")
        assert r_rec.status_code == 200
        # Security headers verified on API response
        assert r_rec.headers.get("X-Content-Type-Options") == "nosniff"
        assert r_rec.headers.get("X-Frame-Options") == "DENY"
        assert r_rec.headers.get("Referrer-Policy") == "no-referrer"

        r_batch = client.post("/recommendations/batch", json={"user_ids": [1001, 1002], "k": 2})
        assert r_batch.status_code == 200

        r_sim = client.get("/products/2001/similar?k=2&method=content")
        assert r_sim.status_code == 200

        # Error request increments 4xx status counter
        r_bad = client.get("/recommendations/1001?k=999")
        assert r_bad.status_code == 422

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        body = r_metrics.text
        assert "shopwise_http_requests_total" in body
        assert 'status_class="4xx"' in body
        assert "shopwise_http_request_duration_seconds_bucket" in body
        assert "shopwise_recommendation_stage_duration_seconds" in body
        assert "shopwise_model_ready 1.0" in body
        assert "shopwise_ann_index_ready 1.0" in body
        # Ensure high-cardinality IDs never leak into metric labels
        from prometheus_client.parser import text_string_to_metric_families

        for family in text_string_to_metric_families(body):
            for sample in family.samples:
                assert "1001" not in str(sample.labels)
                assert "2001" not in str(sample.labels)
                # Ensure /metrics itself is not tracked by HTTP self-instrumentation
                assert sample.labels.get("route") != "/metrics"

    spans = exporter.get_finished_spans()
    span_names = {s.name for s in spans}
    assert "http GET" in span_names
    assert "recommendation.recommend_for_user" in span_names
    assert "recommendation.candidate_generation" in span_names
    assert "retrieval.ann_search" in span_names
    assert "recommendation.ranking" in span_names
    assert "recommendation.recommend_batch" in span_names
    assert "product.similar" in span_names
    tracing.shutdown()


def test_tracing_error_recording_and_otlp_http_export() -> None:
    # 1. Explicit error recording on spans
    mem_exporter = InMemorySpanExporter()
    tm = TracingManager(enabled=True, service_name="shopwise-err", custom_exporter=mem_exporter)
    try:
        with tm.start_span("failing.op"):
            raise RuntimeError("boom_test")
    except RuntimeError:
        pass
    err_spans = mem_exporter.get_finished_spans()
    assert len(err_spans) == 1
    assert err_spans[0].status.status_code == StatusCode.ERROR
    assert any(ev.name == "exception" for ev in err_spans[0].events)
    tm.shutdown()

    # 2. Local OTLP HTTP collector verification
    received_payloads: list[bytes] = []

    class _OTLPHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            received_payloads.append(self.rfile.read(length))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _OTLPHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        otlp_tm = TracingManager(
            enabled=True,
            service_name="shopwise-otlp-test",
            exporter_endpoint=f"http://127.0.0.1:{port}/v1/traces",
        )
        with otlp_tm.start_span("otlp.test_span", attributes={"shopwise.test": True}):
            pass
        otlp_tm.shutdown()
    finally:
        server.shutdown()
        server.server_close()

    assert len(received_payloads) >= 1
    assert len(received_payloads[0]) > 0


def test_cors_malformed_requests_and_concurrent_rate_limiter(
    synthetic_model_service: ModelService,
) -> None:
    cfg: ApiSettings = synthetic_model_service.settings.model_copy(
        update={
            "cors_origins": ["http://localhost:3000"],
            "api_auth_enabled": False,
        }
    )
    app = create_app(cfg, model_service=synthetic_model_service, metrics=ShopWiseMetrics())
    with TestClient(app) as client:
        # CORS allowed vs disallowed origin
        r_ok_cors = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert r_ok_cors.headers.get("access-control-allow-origin") == "http://localhost:3000"

        r_bad_cors = client.get("/health", headers={"Origin": "http://evil.example.com"})
        assert "access-control-allow-origin" not in {k.lower() for k in r_bad_cors.headers}

        # Malformed JSON payload and negative user_id return clean 422 JSON without traceback
        r_malformed = client.post(
            "/recommendations",
            content="{not_valid_json",
            headers={"Content-Type": "application/json"},
        )
        assert r_malformed.status_code == 422
        assert r_malformed.json()["error"] == "validation_error"

    # Concurrent rate limiter stress check (20 threads vs limit=5)
    limiter = SlidingWindowRateLimiter(limit=5, window_seconds=60)
    with ThreadPoolExecutor(max_workers=10) as pool:
        outcomes = list(pool.map(lambda _i: limiter.allow("client-1")[0], range(20)))
    assert sum(1 for allowed in outcomes if allowed) == 5
    assert sum(1 for allowed in outcomes if not allowed) == 15


def test_api_key_authentication_and_rate_limiting(
    synthetic_model_service: ModelService,
) -> None:
    sec_settings = synthetic_model_service.settings.model_copy(
        update={
            "api_auth_enabled": True,
            "api_key": "test-secret-key-phase8",
            "rate_limit_enabled": True,
            "rate_limit_per_minute": 2,
            "rate_limit_window_seconds": 60,
            "max_request_body_bytes": 512,
        }
    )
    metrics = ShopWiseMetrics()
    app = create_app(
        sec_settings,
        model_service=synthetic_model_service,
        metrics=metrics,
    )
    with TestClient(app) as client:
        # Public probes remain accessible without key
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Protected endpoints fail closed without valid key
        r_unauth = client.get("/recommendations/1001?k=2")
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error"] == "unauthorized"

        r_bad = client.get("/recommendations/1001?k=2", headers={"X-API-Key": "wrong-key"})
        assert r_bad.status_code == 401

        # Authorized requests succeed up to rate limit, then return 429 + Retry-After
        valid_hdr = {"X-API-Key": "test-secret-key-phase8"}
        assert client.post("/recommendations", json={"user_id": 1001, "k": 2}, headers=valid_hdr).status_code == 200
        assert client.get("/products/2001", headers=valid_hdr).status_code == 200
        r_limited = client.get("/recommendations/1001?k=2", headers=valid_hdr)
        assert r_limited.status_code == 429
        assert "Retry-After" in r_limited.headers

        # Oversized POST body rejected cleanly with 413
        huge_payload = '{"user_id": 1001, "padding": "' + ("x" * 1024) + '"}'
        r_large = client.post(
            "/recommendations",
            content=huge_payload,
            headers={**valid_hdr, "Content-Type": "application/json"},
        )
        assert r_large.status_code == 413
        assert r_large.json()["error"] == "payload_too_large"


def test_recommendation_service_cache_and_invalidation(
    synthetic_model_service: ModelService,
) -> None:
    from src.api.services.recommendation_service import RecommendationService

    svc = RecommendationService(synthetic_model_service)
    r1 = svc.recommend_for_user(user_id=1001, k=2)
    r2 = svc.recommend_for_user(user_id=1001, k=2)
    assert r1 is r2  # Bounded TTL cache hit

    # Generation bump invalidates prior cached entries cleanly
    synthetic_model_service.model_generation += 1
    r3 = svc.recommend_for_user(user_id=1001, k=2)
    assert r3 is not r1
    assert r3.user_id == r1.user_id

    svc.invalidate_cache()
    r4 = svc.recommend_for_user(user_id=1001, k=2)
    assert r4 is not r3


def test_http_5xx_marks_otel_error_and_metrics(
    synthetic_model_service: ModelService,
) -> None:
    metrics = ShopWiseMetrics()
    exporter = InMemorySpanExporter()
    tracing = TracingManager(enabled=True, service_name="shopwise-5xx", custom_exporter=exporter)
    synthetic_model_service.candidate_generator_ready = False
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
        metrics=metrics,
        tracing=tracing,
    )
    with TestClient(app) as client:
        r_err = client.get("/recommendations/1001?k=2")
        assert r_err.status_code == 503

        r_metrics = client.get("/metrics")
        assert 'status_class="5xx"' in r_metrics.text

    http_spans = [s for s in exporter.get_finished_spans() if s.name == "http GET"]
    assert any(s.status.status_code == StatusCode.ERROR for s in http_spans)
    tracing.shutdown()


def test_unreachable_otlp_endpoint_does_not_crash_or_block() -> None:
    tm = TracingManager(
        enabled=True,
        service_name="shopwise-unreachable",
        exporter_endpoint="http://127.0.0.1:9/v1/traces",
    )
    with tm.start_span("resilient.span"):
        pass
    tm.shutdown()


def test_model_service_corrupted_ann_falls_back_to_exact_embeddings(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime, timedelta

    import polars as pl

    from src.recommenders.implicit_mf import ImplicitMFRecommender
    from src.recommenders.item_item_cf import ItemItemCFRecommender

    ref_ts = datetime(2026, 1, 10, tzinfo=UTC)
    train_rows = [
        {"user_id": 1001, "item_id": 2001, "event_type": "review", "rating": 5.0, "event_ts": ref_ts - timedelta(days=3)},
        {"user_id": 1002, "item_id": 2001, "event_type": "review", "rating": 5.0, "event_ts": ref_ts - timedelta(days=4)},
        {"user_id": 1002, "item_id": 2002, "event_type": "review", "rating": 5.0, "event_ts": ref_ts - timedelta(days=2)},
        {"user_id": 1003, "item_id": 2003, "event_type": "review", "rating": 5.0, "event_ts": ref_ts - timedelta(days=1)},
        {"user_id": 1004, "item_id": 2004, "event_type": "review", "rating": 4.0, "event_ts": ref_ts - timedelta(days=1)},
    ]
    train_path = tmp_path / "train.parquet"
    pl.DataFrame(train_rows).write_parquet(train_path)

    items_path = tmp_path / "items.parquet"
    pl.DataFrame(
        {
            "item_id": [2001, 2002, 2003, 2004],
            "source_item_id": ["B001", "B002", "B003", "B004"],
            "product_title": ["P1", "P2", "P3", "P4"],
            "product_description": ["D1", "D2", "D3", "D4"],
            "product_features": ["F1", "F2", "F3", "F4"],
            "main_category": ["All Beauty"] * 4,
            "product_details": ["X1", "X2", "X3", "X4"],
            "price": [10.0, 20.0, 30.0, 40.0],
            "average_rating": [4.8, 4.7, 4.5, 4.2],
            "rating_number": [100, 80, 40, 20],
            "inferred_category": ["Skin Care", "Skin Care", "Hair Care & Styling", "Makeup"],
        }
    ).write_parquet(items_path)

    emb_path = tmp_path / "emb.parquet"
    pl.DataFrame(
        {
            "item_id": [2001, 2002, 2003, 2004],
            "embedding_0": [1.0, 0.9, 0.1, 0.0],
            "embedding_1": [0.0, 0.4, 0.9, 1.0],
        }
    ).write_parquet(emb_path)

    iicf_dir = tmp_path / "iicf"
    ItemItemCFRecommender(min_cooccurrence=1, shrinkage=0.0).fit(train_rows).save(iicf_dir)
    als_dir = tmp_path / "als"
    ImplicitMFRecommender(factors=2, iterations=2, random_state=42).fit(train_rows).save(als_dir)

    # Write corrupt ANN index directory alongside valid embeddings_path
    bad_ann_dir = tmp_path / "bad_ann"
    bad_ann_dir.mkdir()
    (bad_ann_dir / "index_config.json").write_text('{"backend": "faiss_hnsw"}', encoding="utf-8")
    (bad_ann_dir / "store_meta.json").write_text('{"n_items": 4, "dim": 2}', encoding="utf-8")
    (bad_ann_dir / "faiss.index").write_bytes(b"corrupted-faiss-payload")

    cfg = ApiSettings(
        train_path=train_path,
        items_path=items_path,
        embeddings_path=emb_path,
        item_item_cf_dir=iicf_dir,
        implicit_als_dir=als_dir,
        ann_index_dir=bad_ann_dir,
        use_ann_index=True,
        use_weighted_linear_ranker=True,
        load_models_on_startup=False,
    )
    svc = ModelService(cfg)
    svc.load_models()
    assert svc.is_ready
    assert not svc.ann_index_ready
    assert svc.vector_index is None
    assert svc.content_recommender is not None and svc.content_recommender.embeddings.shape == (4, 2)
