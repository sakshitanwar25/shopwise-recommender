# Phase 8 Architecture: Low-Latency Serving, ANN Retrieval, Observability & Security

## 1. End-to-End Serving Flow

```text
Client Request
  |
  v
CORSMiddleware (restricted origins, GET/POST, X-API-Key header)
  |
  v
RequestLoggingMiddleware (X-Request-ID correlation + duration logging)
  |
  v
ObservabilityMiddleware (Prometheus HTTP counters/histograms + OTel root span)
  |
  v
SecurityMiddleware (1 MiB size limit, constant-time API key auth, sliding-window rate limit, security headers)
  |
  v
FastAPI Endpoints (/health, /ready, /metrics, /recommendations*, /products*)
  |
  v
RecommendationService (Bounded TTL LRU cache keyed by model_generation + OTel spans + stage metrics)
  |
  v
RankedRecommendationEngine (Phase 6 LTR)
  |-- CandidateGenerationOrchestrator (Phase 5 RRF Fusion)
  |     |-- PopularityCandidateGenerator
  |     |-- ContentBasedCandidateGenerator -> FaissANNVectorIndex (data/models/ann_index/)
  |     |-- ItemItemCFCandidateGenerator
  |     |-- ImplicitALSCandidateGenerator (startup-validated read-only factors + cached active items)
  |-- RankingFeatureExtractor (40-feature non-leaking matrix)
  |-- HistGradientBoosting / NeuralLTR Ranker
```

---

## 2. Bottlenecks Resolved & Measured Gains

1. **FAISS HNSW Retrieval (`src/retrieval/`):**
   - Replaced `112,565 x 384` full-catalog dense multiplication + full-array `argpartition` with persisted `faiss.IndexHNSWFlat` (`M=32`, `efConstruction=128`, `efSearch=128`).
   - Reduced `source_content_based` P50 from **`359.56 ms`** to **`13.50 ms`** (`26.6x` speedup) in isolated API profiling (`835.77 ms` -> `8.83 ms` standalone across 300 validation users), while maintaining **`0.9940` Recall@10** and **`0.9997` Top-10 ranked recommendation overlap** with exact retrieval.
   - Shared `EmbeddingStore` arrays by reference between `FaissANNVectorIndex` and `RankingFeatureExtractor` (no duplicate 172 MB embedding allocation).

2. **Implicit ALS Inference Optimization (`src/recommenders/implicit_mf.py`):**
   - Added `validate_and_cache_inference_state()` called once at startup in `ModelService.load_models()`, checking `np.isfinite` once, locking factor arrays read-only (`write=False`), and precomputing contiguous active item factors/IDs/lookup maps.
   - Added early exit when no active ALS user factors exist (`fallback_users` only), eliminating wasted item-factor allocation on cold-start users.
   - Reduced `source_implicit_als` P50 from **`92.36 ms`** to **`7.84 ms`** (`11.8x` speedup) and dropped 10-request `tracemalloc` allocation peak from **`330.75 MB`** to **`1.54 MB`** (`99.5%` reduction).

3. **Bounded Read-Only Lookup Caching (`src/api/services/recommendation_service.py`):**
   - Thread-safe `_BoundedTTLCache` (enabled via `SHOPWISE_CACHE_ENABLED=true`, `1024` max entries, `300s` TTL) keyed by `model_generation` so reloads/shutdowns automatically invalidate cached outputs.

---

## 3. Related Documentation
- [Phase 8 Implementation Plan](phase-8-implementation-plan.md)
- [ANN Retrieval Architecture](phase-8-ann-retrieval.md)
- [Observability (Prometheus & OpenTelemetry)](phase-8-observability.md)
- [API Security Hardening](phase-8-security.md)
- [Deployment & Operations Guide](phase-8-deployment.md)
