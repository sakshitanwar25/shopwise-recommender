# Performance Summary (Verified Historical Measurements)

All metrics below are reproduced from prior measured benchmarks stored in `reports/phase-8/` (no fabricated numbers).

## Single-User Latency & Optimization (`cache_enabled=False`)
Source: `reports/phase-8/phase-8-final-report.md` and `reports/phase-8/performance_optimized.md` (Windows, Python 3.13.3, 2 CPU cores):

| Benchmark | Phase 7 Baseline P50 | Phase 8 Optimized P50 | P95 (Optimized) | Speedup |
| :--- | ---: | ---: | ---: | :--- |
| `source_content_based` | 359.56 ms | 13.50 ms | 62.48 ms | **26.6x** |
| `source_implicit_als` | 92.36 ms | 7.84 ms | 25.18 ms | **11.8x** |
| `orchestrator_generate` | 456.62 ms | 34.76 ms | 100.23 ms | **13.1x** |
| `GET /recommendations/{user_id}` (warm, `k=10`) | 493.73 ms | 43.46 ms | 145.69 ms | **11.4x** |
| `GET /recommendations/{user_id}` (cold, `k=10`) | 70.49 ms | 37.79 ms | 115.24 ms | **1.9x** |
| `POST /recommendations` (warm, `k=10`) | 501.29 ms | 43.44 ms | 101.16 ms | **11.5x** |
| `POST /recommendations/batch` (`n=25, k=10`) | 991.75 ms | 907.93 ms | 1448.12 ms | **1.09x** |
| `GET /products/{id}/similar?method=content` | 40.47 ms | 12.05 ms | 25.98 ms | **3.4x** |
| `tracemalloc` peak (10 warm requests) | 330.75 MB | 1.54 MB | — | **-99.5%** |

- **Startup load time:** `14.63 s` → `19.41 s` (+4.78 s to load persisted HNSW graph).
- **Memory RSS:** Start `350.1 MB` → Peak after load `1263.1 MB` → Steady state `1062.2 MB`.

## Multi-Concurrency Load Test (`cache_enabled=False`)
Source: `reports/phase-8/load_test_results.md`:

| Endpoint | Concurrency | RPS | P50 (ms) | P95 (ms) | Error % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `GET /health` | 1 | 143.06 | 4.43 | 8.26 | 0.00% |
| `GET /recommendations/{user_id}` | 1 | 6.42 | 79.72 | 489.29 | 0.00% |
| `GET /recommendations/{user_id}` | 4 | **17.89** | 180.54 | 689.77 | 0.00% |
| `GET /recommendations/{user_id}` | 16 | 2.94 | 3283.25 | 13635.19 | 0.00% |
| `GET /products/{id}/similar?method=content` | 1 | 97.04 | 7.85 | 19.85 | 0.00% |

## Offline Ranking & ANN Quality
Source: `reports/phase-6/test_model_comparison.csv` (4,920 test query groups) and `reports/phase-8/ann_evaluation.md`:
- `weighted_linear` LTR ranker: Test `NDCG@10 = 0.00716`, `MAP@10 = 0.00605`, `MRR@10 = 0.00629`, `Recall@10 = 0.01045`, `CatalogCoverage@10 = 17.41%` (vs `phase5_fusion` `NDCG@10 = 0.00579`).
- `hist_gbdt_ltr`: Test `NDCG@10 = 0.00642`, `MAP@10 = 0.00520`, `MRR@10 = 0.00544`.
- `faiss_hnsw_m32_ef128`: `Recall@10 = 0.9940`, `Recall@100 = 0.9870`, standalone P50 `5.606 ms` vs exact `31.498 ms`.
- End-to-end Exact vs ANN (300 warm validation users): `Top-10 overlap = 0.9997`, identical `NDCG@10 = 0.01444`, `29.1x` pipeline speedup.

## Not Yet Measured
- Browser frontend Web Vitals / Lighthouse scores (Node.js/Playwright unavailable in this build sandbox).
- New `/products` catalog linear search P50/P95 under load on the full `112,565`-item catalog.
