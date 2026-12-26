# Phase 8 Implementation Plan: Low-Latency Serving Optimization & Observability

**Project:** ShopWise Recommender
**Base Phase:** Phase 7 Production Recommendation Serving API (`966a8b3`)
**Environment:** Windows / Python 3.13.3 / `uv` / CPU inference

---

## 1. Executive Summary & Audit Findings

Phase 7 delivered a working FastAPI serving stack (`src/api/`) backed by Phase 5 multi-source candidate generation (`Popularity`, `ContentBased`, `ItemItemCF`, `ImplicitALS` with RRF fusion) and Phase 6 Learning-to-Rank (`HistGradientBoostingRanker` + `RankingFeatureExtractor`).

Before optimizing, our code audit verified the primary runtime hotspots in the current serving path:

1. **Full-Catalog Dense Matrix Multiplication (`ContentBasedRecommender`)**: Every warm-user request multiplies the user profile `(1, 384)` against all `112,565 x 384` embeddings followed by full-array `argpartition` and masking (`src/recommenders/content_based.py`). `/products/{id}/similar` (`content` fallback) executes the same full `112,565 x 384` dot product per call.
2. **Repeated Per-Request `np.isfinite` & Active-Item Array Rebuilds (`ImplicitMFRecommender`)**: Every call to `recommend_batch_with_scores()` runs `np.all(np.isfinite(self.user_factors))` across `448,899 x 64` floats and `np.all(np.isfinite(self.item_factors))` across `78,488 x 64` floats, copies `_active_item_mask`, executes `np.flatnonzero`, fancy-indexes `item_factors[active_item_indices]`, and builds a ~75K-entry Python dict (`active_col_lookup`) — even for single-user or cold-start requests (`src/recommenders/implicit_mf.py`).
3. **Startup & Feature Allocation Overhead**: `ModelService.load_models()` converts `485,976` Polars interaction rows into Python dicts via `train_df.to_dicts()`, `PopularityCandidateGenerator.generate_batch()` loops `generate()` per user, and `RecommendationService` performs repeated lookups on immutable catalog/popularity results.

---

## 2. Target Architecture

```text
Client Request
  |
  v
Security & Observability Middleware
  |-- API Key Auth (optional HMAC verify on protected paths)
  |-- Sliding-Window Rate Limiter (single-worker configurable)
  |-- Body Size Guard + Security Headers + Request ID
  |-- Prometheus HTTP Metrics (/metrics excluded) + OTel Span
  |
  v
FastAPI Routers (/health, /ready, /recommendations*, /products*, /metrics)
  |
  v
RecommendationService (Bounded Read-Only Lookup Cache)
  |
  v
RankedRecommendationEngine (Phase 6)
  |-- CandidateGenerationOrchestrator (Phase 5)
  |     |-- PopularityCandidateGenerator (vectorized batch path)
  |     |-- ContentBasedCandidateGenerator -> ANNVectorIndex (FAISS HNSW)
  |     |-- ItemItemCFCandidateGenerator
  |     |-- ImplicitALSCandidateGenerator (startup-validated cached buffers)
  |-- RankingFeatureExtractor
  |-- HistGradientBoostingRanker
```

---

## 3. Dependency Decisions

| Package | Role | Why Chosen | Windows Python 3.13 Verified |
| :--- | :--- | :--- | :--- |
| `faiss-cpu>=1.16.1` | Exact (`IndexFlatIP`) and ANN (`IndexHNSWFlat`, `IndexIVFFlat`) cosine retrieval | Native prebuilt wheel resolves in ~1.3s; supports fast C++ HNSW/IVF search and native binary disk persistence (`write_index` / `read_index`) | Yes |
| `prometheus-client` | Prometheus counters, histograms, gauges, `/metrics` exposition | Standard Python Prometheus client, lightweight, already present transitively | Yes |
| `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http` | Distributed tracing spans and optional OTLP HTTP export | Official OTel Python SDK with graceful no-op/in-memory testing support | Yes |
| `psutil` | Process RSS memory & CPU measurement for profiling and `/metrics` gauges | Cross-platform process resource telemetry | Yes |

---

## 4. Workstreams, Deliverables, and Acceptance Criteria

| Workstream | Key Deliverables | Acceptance Criteria |
| :--- | :--- | :--- |
| **A. Profiling & Baseline** | `scripts/profile_recommendation_api.py`, `reports/phase-8/performance_baseline.{md,csv}` | Reproducible startup, stage breakdown (`cProfile` + `tracemalloc` + `psutil`), and HTTP P50/P95/P99 latency captured on unmodified Phase 7 baseline |
| **B. ANN Retrieval** | `src/retrieval/` (`index_config.py`, `base_index.py`, `embedding_store.py`, `exact_index.py`, `ann_index.py`, `index_builder.py`), `scripts/build_ann_index.py`, `scripts/evaluate_ann_index.py`, `reports/phase-8/ann_evaluation.{md,csv}` | Reuse `item_embeddings_v2.parquet` cleanly; non-finite filtering; L2 normalization; exact `item_id` preservation; category + seen-item filtering; disk save/load; Recall@10/20/50/100 & latency vs `ExactIndex` measured |
| **C. Pipeline Integration** | Integrate `BaseVectorIndex` into `ContentBasedCandidateGenerator`, `ContentBasedRecommender`, and `ModelService`; `reports/phase-8/ann_vs_exact_pipeline_comparison.csv` | Zero disruption to Popularity/ItemItemCF/ALS/provenance/RRF/cold-start/LTR; exact vs ANN candidate recall & end-to-end ranking comparison recorded |
| **D. Inference Optimization** | Optimize `ImplicitMFRecommender` active-factor caching & finiteness check caching, `PopularityCandidateGenerator` batch path, bounded lookup cache in `RecommendationService` with invalidation | Identical numerical recommendations preserved within floating-point tolerance; measurable latency reduction on ALS & total request path |
| **E. Prometheus Monitoring** | `src/observability/metrics.py`, middleware + `GET /metrics` route | Bounded-cardinality labels only (no `user_id`/`product_id`), single registry safety for `create_app()` tests, `/metrics` excluded from recursive HTTP self-timing |
| **F. OpenTelemetry Tracing** | `src/observability/tracing.py`, spans across API/Service/CG/ANN/CF/Ranking/Batch | Disabled or OTLP mode never blocks startup/inference when collector unreachable; spans verified in unit tests |
| **G. Security Hardening** | `src/api/security.py`, `ApiSettings` flags, headers/CORS/size limit/rate limit/auth | Constant-time `hmac.compare_digest` key check, configurable rate limit (single-worker documented), non-leaky errors, clean security tests |
| **H. Load Testing** | `scripts/load_test_api.py`, `reports/phase-8/load_test_results.{md,csv}` | Real multi-concurrency HTTP benchmarks against FastAPI app measuring RPS, Mean/P50/P95/P99, errors, CPU, RSS |
| **I. Deployment & Docs** | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.env.example`, `docs/phase-8-*.md`, `reports/phase-8/phase-8-final-report.md`, `README.md` | Non-root hardened Dockerfiles, external ANN index volume mount, optional `--profile observability`, all tests + `ruff` green |

---

## 5. Risks & Mitigations

- **Cold-start / Filtered Category Over-Fetch in HNSW**: Post-filtering an HNSW top-K query when a category has few items (e.g. `Nail Care` or `Eye Makeup`) can return fewer than `K` results. *Mitigation:* Adaptive candidate oversampling (`efSearch` + iterative multiplier) plus clean `ExactIndex` subset fallback if filtered results fall short when allowed set is small.
- **Prometheus Duplicate Collector Registration Across Test Suites**: Multiple `create_app()` calls in pytest fail if metrics register into default global registry twice. *Mitigation:* Explicit custom `CollectorRegistry` or idempotent singleton metric definitions cleanly bound cleanly to our metrics helper.
- **High-Cardinality Metric Explosion**: Putting `user_id` or `product_id` into Prometheus labels causes unbounded OOM growth. *Mitigation:* Restrict labels strictly to low-cardinality dimensions (`method`, `route_template`, `status_class`, `source`, `stage`).
- **OpenTelemetry Hang on Missing Collector**: Default batch exporters retry or flush on shutdown if pointed at dead hosts. *Mitigation:* Explicit opt-in exporter toggle (`SHOPWISE_OTEL_ENABLED`), short timeouts, and defensive exception handling.
