# Phase 7: API Performance Benchmark Report

Measured via [benchmark_api.py](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/scripts/benchmark_api.py) using FastAPI `TestClient` on Windows 11 (Python 3.13.3, 2 CPU cores, `workers=1`, pool `K = 200`, uninstrumented latency passes separate from `tracemalloc`). Raw metrics: [api_performance_benchmark.csv](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/reports/phase-7/api_performance_benchmark.csv).

---

## 1. Benchmark Summary

| Mode | Endpoint | Requests | Mean (ms) | P50 (ms) | P95 (ms) | Throughput | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `mock_asgi_overhead` | `GET /recommendations/{user_id}` (`k=10`) | 50 | 14.60 | 10.56 | 33.68 | 68.5 req/s | Isolates FastAPI/Pydantic/middleware overhead |
| `real_end_to_end` | `GET /health` | 50 | 16.81 | 7.35 | 81.36 | 59.5 req/s | Lightweight JSON liveness check |
| `real_end_to_end` | `GET /products/{product_id}` | 20 | **9.29** | 8.06 | 11.30 | **107.7 req/s** | Catalog lookup (`112,565` items) |
| `real_end_to_end` | `GET /products/{product_id}/similar` (`k=10`) | 20 | **35.99** | 38.26 | 47.97 | 27.8 req/s | Item-Item CF / MiniLM cosine similarity |
| `real_end_to_end` | `GET /recommendations/{user_id}` (`k=10, pool=200`) | 30 | 521.21 | 471.87 | 636.80 | 1.92 req/s | 25 warm + 5 cold sequential end-to-end |
| `real_end_to_end` | `POST /recommendations/batch` (`25` users, `k=10`) | 4 | **1,093.57** | 983.82 | 1,092.90 | **22.9 users/s** | `43.7 ms/user` (`346.65 MB` traced peak) |

- **Startup Initialization Time**: `15.51s` full end-to-end (`16.31s` in smoke test) loading `112,565` product metadata records, `485,976` compact binary-searchable training interactions, `112,565 x 384` embeddings, Item-Item CF CSR graph, `64`-factor Implicit ALS matrices, and `neural_ltr` (`best_ranker`).
- **Batch Efficiency**: Batch endpoint (`POST /recommendations/batch`) achieves **11.9x higher user throughput** (`22.9 users/s` vs `1.92 users/s` single-user sequential) by amortizing dense Content-Based and ALS projections across user rows.
- **Observed Latency Bottleneck**: Single-user `GET /recommendations/{user_id}` (~`472 ms` P50) is dominated by full-catalog dense Content-Based cosine multiplication (`112,565 x 384`) and `ImplicitMFRecommender` `np.isfinite` scanning (`448,899 x 64`), whereas Phase 6 Stage-2 feature extraction + ranking contributes under `10 ms` per request. Adding an ANN index (e.g., FAISS/HNSW) is the primary latency optimization for Phase 8.
