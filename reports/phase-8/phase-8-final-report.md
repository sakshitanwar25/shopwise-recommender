# Phase 8 Final Engineering Report: Low-Latency Serving Optimization & Observability

## 1. Executive Summary
Phase 8 profiled, optimized, instrumented, secured, and load-tested the Phase 7 ShopWise Recommendation API (`src/api/`). Replacing full-catalog dense matrix scans with a persisted FAISS HNSW index (`src/retrieval/`) and eliminating per-request factor finiteness scans and matrix copies in `ImplicitMFRecommender` reduced single-user warm recommendation latency (`GET /recommendations/{user_id}`, uncached) from **493.73 ms P50 (`2.16 RPS`)** to **43.46 ms P50 (`14.40 RPS`)** — an **`11.4x` P50 speedup** — while maintaining **`0.9997` Top-10 recommendation overlap** and identical ranking metrics (`NDCG@10 = 0.01444`, `Precision@10 = 0.00233`, `Recall@10 = 0.02000`) across 300 warm validation users.

---

## 2. Baseline vs Post-Optimization Performance (`cache_enabled=False`)

Measured with `scripts/profile_recommendation_api.py`:

| Metric / Endpoint | Phase 7 Baseline P50 | Phase 8 Optimized P50 | Speedup / Change |
| :--- | ---: | ---: | :--- |
| `source_content_based` | 359.56 ms | 13.50 ms | **26.6x faster** |
| `source_implicit_als` | 92.36 ms | 7.84 ms | **11.8x faster** |
| `orchestrator_generate` | 456.62 ms | 34.76 ms | **13.1x faster** |
| `engine_recommend_warm` | 478.35 ms | 68.34 ms | **7.0x faster** |
| `GET /recommendations/{user_id}` (warm, `k=10`) | 493.73 ms (`2.16 RPS`) | 43.46 ms (`14.40 RPS`) | **11.4x faster P50 / 6.7x RPS** |
| `GET /recommendations/{user_id}` (cold, `k=10`) | 70.49 ms (`11.74 RPS`) | 37.79 ms (`21.32 RPS`) | **1.9x faster P50** |
| `POST /recommendations` (warm, `k=10`) | 501.29 ms (`2.21 RPS`) | 43.44 ms (`20.30 RPS`) | **11.5x faster P50 / 9.2x RPS** |
| `POST /recommendations/batch` (`n=25, k=10`) | 991.75 ms | 907.93 ms | **1.09x** |
| `GET /products/{id}/similar?method=content` | 40.47 ms (`23.56 RPS`) | 12.05 ms (`64.50 RPS`) | **3.4x faster P50** |
| `tracemalloc` Peak (10 Warm Requests) | 330.75 MB | 1.54 MB | **-99.5% transient allocation** |
| Startup Load Time (`model_service.load_models`) | 14.63 s | 19.41 s | +4.78 s (includes persisted HNSW load) |

---

## 3. ANN Retrieval Evaluation (`reports/phase-8/ann_evaluation.md`)
Evaluated on `112,565 x 384` L2-normalized MiniLM embeddings (`200` weighted multi-item profile queries):
- `exact_cosine`: Recall@10 `1.0000`, Recall@100 `1.0000`, P50 `31.498 ms`, P95 `46.855 ms`
- `faiss_hnsw_m16_ef32`: Recall@10 `0.9880`, Recall@100 `0.9764`, P50 `4.859 ms`, Build `73.86 s`, Disk `350.2 MB`
- **`faiss_hnsw_m32_ef128` (Selected)**: Recall@10 **`0.9940`**, Recall@20 **`0.9943`**, Recall@100 **`0.9870`**, P50 **`5.606 ms`**, P95 **`7.897 ms`**, Reload `1.67 s`, Build `101.66 s` (`162.29 s` production build with metadata), Disk `363.92 MB`
- `faiss_ivf_n256_p32`: Recall@10 `0.9525`, Recall@100 `0.9287`, P50 `5.932 ms`, Build `3.86 s`

---

## 4. End-to-End Exact vs ANN Quality (`reports/phase-8/ann_vs_exact_pipeline_comparison.md`)
Evaluated on `300` warm validation users (`seed=42`, full Phase 5 + Phase 6 ranking pipeline):
- `exact_content_pipeline`: CB P50 `835.77 ms`, Pipeline P50 `859.44 ms`, `CandRecall@200 = 0.07000`, `NDCG@10 = 0.01444`, `Precision@10 = 0.00233`, `MRR = 0.01275`
- `ann_hnsw_pipeline`: CB P50 **`8.83 ms`**, Pipeline P50 **`29.53 ms`** (`29.1x` speedup), `CandRecall@200 = 0.07000`, `NDCG@10 = 0.01444`, `Precision@10 = 0.00233`, `MRR = 0.01275`, Top-10 Ranked Overlap **`0.9997`**, CB Pool@200 Overlap `0.8451`.

---

## 5. Multi-Concurrency Load Test (`reports/phase-8/load_test_results.md`, uncached)
- **Concurrency 1:** `GET /health` `143.06 RPS` (`P50=4.43 ms`); `GET /recommendations/{uid}` `6.42 RPS` (`P50=79.72 ms`); `GET /products/{id}/similar?method=content` `97.04 RPS` (`P50=7.85 ms`); `0.00%` errors.
- **Concurrency 4:** `GET /recommendations/{uid}` peaked at **`17.89 RPS`** (`P50=180.54 ms`, `0.00%` errors).
- **Concurrency 16:** CPU-bound threadpool + GIL contention saturates single-worker throughput (`2.94 RPS`, `P50=3283 ms`, `0.00%` errors), indicating multi-replica horizontal scaling behind an ingress/gateway rather than raising thread concurrency inside one worker.

---

## 6. Observability, Security, and Deployment Deliverables
- **Observability (`src/observability/`):** Bounded-cardinality Prometheus `/metrics` (zero user/product labels, `/metrics` excluded from recursive timing; verified live over HTTP against Uvicorn), OpenTelemetry nested spans (`http`, `recommendation.recommend_for_user`, `recommendation.candidate_generation`, `retrieval.ann_search`, `recommendation.ranking`, `recommendation.recommend_batch`, `product.similar`) with explicit exception/status error recording and `2.0s` OTLP HTTP exporter timeout (verified against a local OTLP HTTP receiver).
- **Security (`src/api/security.py`):** Constant-time `hmac.compare_digest` API key validation (`SHOPWISE_API_AUTH_ENABLED`), thread-safe single-worker sliding-window rate limiting (`429` + `Retry-After`), `1 MiB` request body guard (`413`), restrictive CORS, security headers.
- **Deployment & Independent Audit:** Updated `docker-compose.yml` (`--profile observability` with `deploy/prometheus.yml` and external `./data` mount) and `.env.example`. `docker compose config --quiet` passed; Docker daemon was not running on the local Windows workstation, so container runtime build/scrape remains blocked by environment. Full independent audit findings, batch/startup/2-vCPU root-cause diagnostics, and the `139 passed` post-fix verification matrix are documented in [phase-8-final-verification.md](phase-8-final-verification.md).
