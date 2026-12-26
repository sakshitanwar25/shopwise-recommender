# Phase 8 Independent Final Verification & Gap Closure

**Repository:** `sakshitanwar25/shopwise-recommender` (`main`)
**Verification Date:** 2026-12-13
**Environment:** Windows, Python 3.13.3, `cpu_count=2`, `torch_threads=2`, `faiss_omp_threads=2`

---

## 1. Master Verification Matrix

| Feature | Implementation Status | Test Performed | Actual Result | Evidence | Remaining Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FAISS HNSW ANN Build, Reload & Determinism** | **VERIFIED** | Double reload of `data/models/ann_index`, `similar_items(k=10)` equality, 50-query exact vs ANN spot check | `n_items=112,565`, `dim=384`, exact reload equality `True`, spot `Recall@10 = 1.0000` (and `0.9940` on 200 multi-item queries in `ann_evaluation.md`) | `reports/phase-8/ann_evaluation.md`, `tests/retrieval/test_retrieval_index.py`, live verification run (`[ANN_VERIFY]`) | Approximate HNSW search trades `~0.6%` Recall@10 vs exact cosine; narrow categories (`<= 4096`) use subset dot product |
| **ANN Mismatch, Invalid Vectors & Filtering** | **VERIFIED** | Synthetic dimension/count/backend mismatch tests (`test_faiss_dimension_and_count_mismatch_raises`), NaN/Inf/zero-norm tests, real `Skin Care` category & seen-item exclusion | Fixed load ordering defect so type/dim/count mismatches raise `ValueError`; `ModelService` falls back safely to exact embeddings when `embeddings_path` exists; invalid rows dropped cleanly | `src/retrieval/ann_index.py`, `src/api/services/model_service.py`, `tests/retrieval/test_retrieval_index.py` | Runtime `ModelService` fallback assumes `embeddings_path` Parquet schema matches active catalog IDs |
| **Single-User Latency & Ranking Parity** | **VERIFIED** | Reproducible uncached profiling (`profile_recommendation_api.py`) + 300-user exact vs ANN Phase 5/6 comparison | Warm `GET /recommendations/{uid}` P50 `493.73 ms -> 43.46 ms` (`11.4x`), `NDCG@10 = 0.01444` identical, Top-10 overlap `0.9997` | `reports/phase-8/performance_optimized.md`, `reports/phase-8/ann_vs_exact_pipeline_comparison.md` | Caching disabled in benchmark to report true ML latency; cache enabled by default for repeat requests |
| **Implicit ALS & Memory Optimization** | **VERIFIED** | `validate_and_cache_inference_state()` parity test (`tests/retrieval/`) + 10-request `tracemalloc` & stage timing | `source_implicit_als` P50 `92.36 ms -> 7.84 ms` (`11.8x`); 10-request `tracemalloc` peak `330.75 MB -> 1.54 MB` (`-99.5%`) | `src/recommenders/implicit_mf.py`, `reports/phase-8/performance_optimized.md` | If factor arrays remain writable (direct test mutation), per-request finiteness scan still runs by design |
| **Batch Recommendation Path (`n=25`)** | **VERIFIED** | Isolated batch stage profiling (`pop`, `cb`, `iicf`, `als`, `orch_total`, `feat_25`, `ranker_25`, `engine_batch`) | Batch P50 `991.75 ms -> 907.93 ms` (`1.09x`); `orch_total = 487.46 ms` (`~245 ms` sequential `merge_candidates`), `cb = 143.54 ms` | Diagnostic benchmark output (`audit_diagnostics.py`) | Matrix SGEMM already amortized `B=25` in baseline; HNSW traverses per query and `merge_candidates` loops sequentially |
| **Prometheus `/metrics` Endpoint & Scrape** | **VERIFIED** | Real Uvicorn server HTTP scrape of `/metrics` after traffic + 4xx errors + `TestClient` suite | `GET /metrics` returned `27,666` bytes; incremented counters, histograms, `4xx` counts, ready gauges; zero `user_id`/`product_id`/`API key` or `/metrics` self-tracking | `src/observability/metrics.py`, `tests/api/test_security_and_observability.py`, live Uvicorn scrape (`[LIVE_UVICORN_OK]`) | Custom `prom/prometheus` Docker scraper target connectivity blocked locally (see Docker row) |
| **Prometheus Container Scraping (`deploy/prometheus.yml`)** | **BLOCKED BY ENVIRONMENT** | Inspected `deploy/prometheus.yml` + validated `docker compose config --quiet` | Compose YAML & scrape target (`shopwise-api:8000`) valid, but Docker Engine daemon is stopped on host | `docker-compose.yml`, `deploy/prometheus.yml` | Run `docker compose --profile observability up -d --build` where Docker Desktop/Engine is running |
| **OpenTelemetry Request, Stage & Error Spans** | **VERIFIED** | Audited and fixed missing child/error spans; ran `InMemorySpanExporter` across single/batch/similar/error flows | Verified spans: `http GET`, `recommendation.recommend_for_user`, `recommendation.candidate_generation`, `retrieval.ann_search`, `recommendation.ranking`, `recommendation.recommend_batch`, `product.similar`, plus `StatusCode.ERROR` + exception event | `src/observability/tracing.py`, `src/observability/middleware.py`, `src/retrieval/ann_index.py`, `tests/api/test_security_and_observability.py` | Default `SHOPWISE_OTEL_ENABLED=false` disables tracing until explicitly enabled |
| **OpenTelemetry OTLP HTTP Export** | **VERIFIED** (local OTLP receiver) / **IMPLEMENTED BUT NOT END-TO-END VERIFIED** (external collector backend) | Started real local HTTP `/v1/traces` server with `TracingManager(exporter_endpoint=...)` under live Uvicorn | Delivered `11,096` bytes protobuf OTLP payload over HTTP without blocking request/shutdown | `tests/api/test_security_and_observability.py`, live Uvicorn run (`[OTLP_HTTP_EXPORT_OK]`) | External Jaeger/Tempo/OTel Collector container ingestion not run because Docker Engine is stopped |
| **API Security Hardening & Rate Limiter** | **VERIFIED** | Live Uvicorn HTTP checks: missing/bad/valid `X-API-Key`, disabled auth, 6-thread burst (`429` + `Retry-After`), 413 body limit, CORS allowed vs disallowed, malformed JSON (`422`), 20-thread `SlidingWindowRateLimiter` unit check | Exact fail-closed `401`, concurrent `13x 200 / 7x 429`, `Retry-After: 60`, `413`, `422`, security headers (`nosniff`, `DENY`, `no-referrer`) confirmed | `src/api/security.py`, `tests/api/test_security_and_observability.py`, live Uvicorn run | In-memory limiter is **single-worker only**; multi-worker/multi-replica deployments require Redis or gateway rate limiting |
| **Docker Image Build & Compose Runtime** | **BLOCKED BY ENVIRONMENT** | Ran `docker --version`, `docker info`, `docker compose config --quiet` | Docker CLI `29.6.2` & Compose `5.3.1` installed, Compose YAML valid, but `//./pipe/dockerDesktopLinuxEngine` unavailable | `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Manual container verification required on a host with active Docker daemon |
| **Ruff Lint & Full Test Suite** | **VERIFIED** | `uv run ruff check src tests scripts` and `uv run pytest -v` after all audit fixes | Zero Ruff errors; **`139 passed, 0 failed`** in `51.40s` | `tests/` | `1` pre-existing `StarletteDeprecationWarning` inside FastAPI `TestClient` |

---

## 2. Deep Performance Findings (Section 7)

### A. Startup Latency (`14.63 s` -> `19.41 s`) & Memory Trade-off
Breakdown of `ModelService.load_models()` (`Total RSS = 1248.2 MB`):
- `ProductCatalog.from_parquet`: `4.886 s` (`+289.6 MB` RSS)
- `pl.read_parquet(train)` + `CompactHistoryStore`: `0.299 s` (`+3.6 MB` net RSS)
- `train_df.to_dicts`: `4.114 s` (`+139.7 MB` RSS)
- `PopularityRecommender.fit`: `5.353 s`
- `HistoricalStatisticsStore`: `4.261 s`
- `load_vector_index(ANN)`: `3.850 s` (`+374.4 MB` RSS vs `3.625 s` / `+387.6 MB` initial RSS for exact Parquet `ContentBasedRecommender.fit`, retaining the `194 MB` HNSW graph alongside `172 MB` normalized embeddings so steady-state RSS settles around `1062 MB` vs `788 MB` in Phase 7).
- `ItemItemCF.load` + `ImplicitALS.load+validate` + `BaseRanker.load`: `1.420 s`.

*Note:* Warm OS file caching reduces cold `~19s` load to `11.58s` on subsequent process starts (observed in the live Uvicorn verification run). The startup bottleneck is shared across `PopularityRecommender`/`HistoricalStatisticsStore` iterating Python dict rows (`to_dicts`), not ANN alone; persisted HNSW adds ~194 MB persistent graph memory to buy a `26.6x` `content_based` retrieval speedup.

### B. Batch Inference Bottleneck (`991.75 ms` -> `907.93 ms` for `n=25`)
Timed breakdown of `engine.recommend_batch(n=25, pool_k=200)`:
- `pop`: `18.04 ms`
- `cb`: `143.54 ms` (`~5.7 ms/user` across 25 HNSW traversals + Python `filter_rank_candidates` over `20,000` fetched candidate hits)
- `iicf`: `20.17 ms`
- `als`: `61.06 ms`
- **`orch_total`**: **`487.46 ms`** -> **`~245 ms`** is spent inside sequential `merge_candidates` Python loops/RRF dict merges across the 25 users (`CandidateGenerationOrchestrator.generate_batch`).
- `feat_25`: `85.36 ms` (sequential `extract_for_user` calls)
- `ranker_25`: `10.77 ms` (vectorized PyTorch inference)
- Remainder to HTTP `907.93 ms`: `CompactHistoryStore.get_user_history` x 25 + fallback popularity pass + FastAPI/Pydantic serialization of 250 item objects.

*Conclusion:* Baseline Phase 7 already amortized `B=25` dense embeddings inside a single BLAS `SGEMM` (`(25, 384) @ (384, 112565)`). Switching to HNSW drastically speeds up `B=1` while scaling roughly linearly with `B`, and Python candidate-merging (`merge_candidates`) remains the largest unparallelized batch cost.

### C. Concurrency 16 Spike (`3283.25 ms` P50)
Host runtime inspection showed **`cpu_count=2`**, `torch_threads=2`, `faiss_omp_threads=2`:
- At `concurrency=1`: `6.42 RPS` (`P50 = 79.72 ms`).
- At `concurrency=4`: saturates both CPU cores efficiently at **`17.89 RPS`** (`P50 = 180.54 ms`, `0.00%` errors).
- At `concurrency=16`: 16 parallel requests queue on 2 CPU cores (`8x` oversubscription), causing pure CPU queuing + AnyIO threadpool + GIL contention (`P50 = 3283.25 ms`, `0.00%` errors).
- All serving models (`FaissANNVectorIndex` read-only search, `ImplicitMFRecommender` read-only locked arrays, `SlidingWindowRateLimiter`, `_BoundedTTLCache`) remained thread-safe with `0.00%` error rate across concurrent tests. Horizontal multi-container scaling behind a load balancer is recommended rather than multi-worker forks (`--workers 1` avoids duplicating ~`1 GB` RSS per worker).

---

## 3. Production-Readiness Assessment

- **Application & Serving Readiness:** **Ready for single-worker / replica deployment** with verified `11.4x` single-user P50 speedup (`43.46 ms` uncached), `0.9997` Top-10 ranked fidelity, bounded-cardinality Prometheus `/metrics`, nested + error-recording OpenTelemetry spans, constant-time API key auth, and regression-tested index validation (`139/139` pytest green, zero Ruff issues).
- **Remaining Operational Blockers Before Production Rollout:**
  1. **Docker Compose Runtime Execution:** Build and smoke-test containers on a host with an active Docker Engine:
     ```bash
     docker compose --profile observability up -d --build
     curl -f http://localhost:8000/health
     curl -f http://localhost:8000/ready
     curl -s http://localhost:8000/metrics | head -n 20
     curl -s "http://localhost:8000/recommendations/2272730888568?k=10"
     docker compose down
     ```
  2. **Distributed Rate Limiting:** Replace or supplement single-worker `SlidingWindowRateLimiter` with ingress/gateway or Redis rate limiting when running multiple API replicas.
  3. **OTel Collector Target:** Set `SHOPWISE_OTEL_ENABLED=true` and `SHOPWISE_OTEL_EXPORTER_ENDPOINT` to an active OTLP receiver before expecting cluster trace storage.
