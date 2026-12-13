# Phase 5: Multi-Source Candidate Generation Evaluation Report

## 1. Evaluation Scope & Fairness Protocol

- **Dataset Split**: Amazon Reviews 2023 (`All_Beauty`), temporal split (`train` = 485,976 rows, `validation` = 104,138 rows, `test` untouched).
- **Model Fitting**: `PopularityRecommender` and pretrained artifacts (`item_item_cf`, `implicit_als`, `item_embeddings_v2.parquet`) were trained/generated strictly on `train` data only.
- **Evaluated Validation Populations**:
  - **Warm Validation Users (`6,181` users, `9,180` relevant validation items)**: Users present in both `train` and `validation` (identical population to Phase 2–4 evaluators).
    - `warm_multi_history_ge2`: `1,506` users (`3,870` relevant items)
    - `warm_single_history_eq1`: `3,730` users (`4,267` relevant items)
    - `warm_negative_only`: `945` users (`1,043` relevant items, all train ratings `< 3.0`)
  - **Cold-Start Validation Users (`91,783` users, `94,927` relevant validation items)**: Users in `validation` with zero `train` interactions, served via explicit popularity fallback.
- **Catalog Size**: `112,565` enriched products.
- **Metric Distinction**:
  - **Candidate Recall@K (macro / micro)**: Retrieval recall across the full candidate pool of size `K` (`50, 100, 200, 500`) — measuring how well Stage 1 delivers relevant items into the pool for Phase 6 Learning-to-Rank.
  - **Ranking Quality@10 (`NDCG@10`, `Precision@10`, `Recall@10`, `MAP@10`, `MRR`)**: Measured on the top-10 fused order *before* a downstream Phase 6 ranker is trained.

---

## 2. Individual Candidate Source Comparison (`6,181` Warm Users)

| Source | K=10 NDCG@10 | K=10 Recall@10 | Recall@50 | Recall@100 | Recall@200 | Recall@500 | Hits@200 | Hits@500 | RecCov% | CatCov@500% | Retrieval Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 0.005921 | 0.011541 | 0.028137 | 0.039570 | **0.057286** | **0.081628** | **382** | **550** | **100.00%** | 0.45% | 15.07s |
| `content_based` | **0.008735** | **0.012787** | 0.021859 | 0.027301 | 0.037282 | 0.056452 | 303 | 481 | 84.71% | **96.14%** | 60.62s |
| `implicit_als` | 0.002151 | 0.002854 | 0.009167 | 0.013439 | 0.020331 | 0.039132 | 222 | 439 | 84.71% | 6.78% | 17.24s |
| `item_item_cf` | 0.002248 | 0.002705 | 0.005627 | 0.006336 | 0.006809 | 0.007159 | 109 | 120 | 59.28% | 9.42% | **0.91s** |

### Key Takeaways by Source

- **`popularity`** delivers the highest standalone candidate recall across all pool sizes (`5.729%` @200, `8.163%` @500) and `100%` user coverage, but recommends almost exclusively head items (`505` unique items @500 = `0.45%` catalog coverage).
- **`content_based`** dominates early ranking quality (`NDCG@10 = 0.008735`) and unlocks long-tail personalization (`108,225` unique items @500 = `96.14%` catalog coverage), leaving only the `945` negative-only users (`15.29%`) unserved.
- **`implicit_als`** retrieves `222` hits @200 and `439` hits @500, bridging global popularity and latent user-item clusters (`7,627` unique items @500), also leaving the `945` zero-positive users (`15.29%`) for fallback.
- **`item_item_cf`** is ultra-fast (`0.91s` batch for `6,181` users), high-diversity among collaborative neighbors (`10,599` unique items), and naturally bounded by interaction graph sparsity (`avg_pool_size = 18.16` @500, `59.28%` user coverage).

---

## 3. Merged Pool & Fusion Strategy Comparison (`K = 50, 100, 200, 500`)

All strategies combine the 4 enabled sources (`top_n = K` per source, deduplicated, seen items excluded). `rrf_weighted_k60` applies source weights `popularity=1.2, content_based=1.5, item_item_cf=0.7, implicit_als=0.8`.

| Pool K | Strategy | Candidate Recall@K | Micro Recall@K | Hits / 9,180 | HitRate@K | NDCG@10 | CatCov% | Distinct Cats | Merge Time (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | `union_equal` | 0.034539 | 0.027233 | 250 | 0.039638 | 0.008447 | 37.92% | 7.19 | 12.10s |
| 50 | `minmax_equal` | 0.034407 | 0.027669 | 254 | 0.039961 | 0.008297 | 39.79% | 7.16 | 7.38s |
| 50 | `rank_equal` | 0.034746 | 0.027560 | 253 | 0.039961 | 0.007405 | 37.46% | 7.26 | 7.86s |
| 50 | `rrf_equal_k60` | 0.034840 | 0.027669 | 254 | 0.040285 | 0.006643 | 37.86% | 7.33 | 7.71s |
| 50 | **`rrf_weighted_k60`** | **0.035797** | **0.028540** | **262** | **0.041255** | **0.008476** | **50.82%** | 6.61 | 7.51s |
| 100 | `union_equal` | 0.048722 | 0.039651 | 364 | 0.056949 | 0.008314 | 53.82% | 8.44 | 18.33s |
| 100 | `minmax_equal` | 0.046618 | 0.038562 | 354 | 0.055007 | 0.008184 | 58.06% | 8.12 | 21.05s |
| 100 | `rank_equal` | 0.048657 | 0.040196 | 369 | 0.057596 | 0.005694 | 53.17% | 8.38 | 19.01s |
| 100 | `rrf_equal_k60` | 0.049087 | 0.040523 | 372 | 0.057919 | 0.005500 | 53.34% | 8.34 | 18.48s |
| 100 | **`rrf_weighted_k60`** | **0.050977** | **0.040959** | **376** | **0.058567** | **0.008525** | **64.39%** | 8.06 | 23.12s |
| 200 | `union_equal` | 0.065858 | 0.055120 | 506 | 0.077819 | 0.008267 | 69.90% | 9.34 | 53.50s |
| 200 | `minmax_equal` | 0.063990 | 0.055120 | 506 | 0.076848 | 0.008017 | 74.52% | 8.95 | 49.06s |
| 200 | `rank_equal` | 0.065642 | 0.055556 | 510 | 0.078304 | 0.005363 | 69.18% | 9.34 | 51.49s |
| 200 | `rrf_equal_k60` | 0.065702 | **0.056645** | **520** | **0.079113** | 0.005486 | 69.06% | 9.34 | 49.97s |
| 200 | **`rrf_weighted_k60`** | **0.067098** | 0.054902 | 504 | 0.077819 | **0.008653** | **77.12%** | 9.20 | 48.90s |
| 500 | `union_equal` | 0.104134 | 0.089869 | 825 | 0.123766 | 0.008159 | 86.79% | 9.63 | 151.11s |
| 500 | `minmax_equal` | 0.099684 | **0.092048** | **845** | 0.121987 | 0.008027 | **90.21%** | 9.63 | 149.47s |
| 500 | `rank_equal` | 0.103335 | 0.090196 | 828 | 0.123766 | 0.005470 | 86.20% | 9.61 | 142.32s |
| 500 | `rrf_equal_k60` | 0.102319 | 0.089651 | 823 | 0.123281 | 0.005669 | 86.08% | 9.61 | 153.41s |
| 500 | **`rrf_weighted_k60`** | **0.106739** | 0.091721 | 842 | **0.126840** | **0.008836** | 89.99% | 9.48 | 146.27s |

Across all `6,181` users and all pool sizes `50..500`, **`rec_coverage_pct = 100.0%`** and **`pct_fewer_than_k = 0.0%`**. At `K=500`, `rrf_weighted_k60` improves macro Candidate Recall from `0.081628` (best standalone source, Popularity) to **`0.106739` (+30.76% relative lift; 842 vs 550 hits, +53.1% more relevant items retrieved)** while boosting catalog coverage from `0.45%` to **`89.99%`** (`101,298` unique items).

---

## 4. User Segment & Cold-Start Evaluation (`K = 200`)

Evaluated on `rrf_equal_k60` (warm segments) and global popularity fallback (cold-start users):

| Segment | Users | Relevant Items | Candidate Recall@200 | Micro Recall@200 | HitRate@200 | NDCG@10 | RecCov% | CatCov% | Distinct Cats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `warm_multi_history_ge2` | 1,506 | 3,870 | 0.058009 | 0.044703 | **0.097610** | 0.004080 | 100.0% | 36.56% | 9.43 |
| `warm_single_history_eq1` | 3,730 | 4,267 | **0.070440** | **0.067495** | 0.076139 | 0.005656 | 100.0% | **64.52%** | 9.39 |
| `warm_negative_only` | 945 | 1,043 | 0.059259 | 0.056568 | 0.061376 | 0.007055 | 100.0% | 0.18% | 9.00 |
| `cold_start_zero_history_all` | 91,783 | 94,927 | **0.084553** | **0.083011** | 0.085757 | **0.008968** | 100.0% | 0.18% | 9.00 |

- Warm users with `1` positive interaction still get strong personalized long-tail breadth (`64.52%` catalog coverage) and `7.04%` candidate recall.
- Negative-only (`945` users) and zero-history cold-start users (`91,783` users) receive empty outputs from all personalized sources and cleanly route to `PopularityCandidateGenerator` fallback, preserving `100%` recommendation coverage without poisoning personalized score distributions.

---

## 5. Runtime, Throughput & Memory Benchmark (`pool_k = 200`)

Measured uninstrumented on Windows 11 (2 CPU cores, Python 3.13.3) via `scripts/benchmark_candidate_generation.py` (50 single-user sequential runs: 40 warm + 10 cold; 250-user batch run: 200 warm + 50 cold; separate `tracemalloc` allocation pass):

| Mode | Scope | N Users | Mean Latency (ms/user) | P50 (ms) | P95 (ms) | Throughput (users/sec) | Peak Memory (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `startup_load` | All 4 models & mappings | — | 12,101.08 total | — | — | — | 295.52 (static arrays) |
| `single_user_sequential` | `popularity` | 50 | 0.77 | 0.70 | 0.90 | 1,300.6 | — |
| `single_user_sequential` | `item_item_cf` | 50 | 1.02 | 1.07 | 1.62 | 980.8 | — |
| `single_user_sequential` | `implicit_als` | 50 | 78.74 | 86.40 | 94.88 | 12.7 | — |
| `single_user_sequential` | `content_based` | 50 | 267.98 | 331.00 | 391.03 | 3.7 | — |
| `single_user_sequential` | **`orchestrator_total`** | 50 | **353.83** | 427.22 | 485.69 | 2.83 | 330.68 |
| `batch_orchestration` | **`orchestrator_total`** | 250 | **17.68** | 17.68 | 17.68 | **56.55** | 380.54 |

- **20.0x batching speedup**: Batch inference amortizes dense matrix multiplications (`embeddings.T` and `active_item_factors.T`), dropping orchestrator latency from `353.83 ms/user` sequential to `17.68 ms/user` in batch mode.
- **Single-user bottleneck identified**: `content_based` (`268 ms`) scans `112,565 x 384` dense float32 embeddings and `implicit_als` (`79 ms`) performs `np.isfinite` over `448,899 x 64` factors on each single-user call; deploying an ANN index (e.g., FAISS/HNSW) for embeddings in Phase 7 and caching startup factor finite validation are straightforward future optimizations.
