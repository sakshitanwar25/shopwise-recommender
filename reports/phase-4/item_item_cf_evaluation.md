# Item-Item Collaborative Filtering — Validation Evaluation

## 1. Evaluation Setup

- **Dataset:** Amazon Reviews 2023 (`All_Beauty`), temporal train/validation split (`train_interactions.parquet`: `485,976` rows; `validation_interactions.parquet`: `104,138` rows; `test_interactions.parquet` untouched).
- **Evaluation population:** Exact same `6,181` warm-start validation users used by `PopularityRecommender`, `ContentBasedRecommender`, and Phase 3 `HybridRecommender` (out of `97,964` validation users; `91,783` zero-history cold-start validation users are excluded by the warm-start evaluator).
- **Selected Item-Item CF Configuration:**
  - `weighting = "confidence_weighted"` (`rating >= 4.0 -> 2.0`, `3.0 <= rating < 4.0 -> 0.5`, `< 3.0 -> 0.0`)
  - `similarity_metric = "shrinkage_cooccurrence"` (`cooc / (cooc + shrinkage)`)
  - `top_n_neighbors = 50`, `min_cooccurrence = 1`, `shrinkage = 10.0`, `normalize_scores = False`

---

## 2. Baseline Comparison on Validation (`6,181` Users)

| Model | P@5 | R@5 | NDCG@5 | HR@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | HR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PopularityRecommender` (time-decayed) | 0.001424 | 0.006849 | 0.004339 | 0.007119 | 0.001213 | 0.011541 | 0.005921 | 0.004163 | 0.004309 | 0.012134 |
| `ContentBasedRecommender` V2 | 0.002556 | 0.010895 | 0.008146 | 0.012619 | 0.001537 | 0.012787 | 0.008735 | 0.007128 | 0.008278 | 0.015046 |
| Phase 3 `HybridRecommender` | **0.002783** | **0.012027** | **0.008921** | **0.013752** | **0.001747** | **0.014809** | **0.009813** | **0.007919** | **0.009083** | **0.017149** |
| **`ItemItemCFRecommender` (selected)** | 0.000647 | 0.002458 | 0.002179 | 0.003074 | 0.000421 | 0.002705 | 0.002248 | 0.001968 | 0.002389 | 0.004045 |

---

## 3. Coverage, Latency & Resource Comparison (`K = 10`)

| Model | Unique Items | Catalog Cov (Full 112.6K) | Catalog Cov (Train 78.5K) | User Rec Coverage | Avg Recs / User | % Users `< 10` Recs | Zero-Rec Users | Fit Time (s) | Batch Latency (ms/user) | Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PopularityRecommender` | 11 | 0.01% | 0.01% | 100.00% | 10.00 | 0.00% | 0 | 4.07 | 0.024 | — |
| `ContentBasedRecommender` V2 | 28,803 | 25.59% | 36.70% | 84.71% | 8.47 | 15.29% | 945 | 1.16 | 7.631 | 165.75 |
| Phase 3 `HybridRecommender` | 28,807 | 25.59% | 36.70% | 100.00% | 10.00 | 0.00% | 0 | 5.23 | 7.511 | 165.75 |
| **`ItemItemCFRecommender` (selected)** | 7,354 | 6.53% | 9.37% | 59.28% | 3.82 | 72.38% | 2,517 | 0.22 | 0.043 | 9.77 |

---

## 4. Interpretation

1. **Why pure Item-Item CF trails Content-Based V2 and Hybrid:**
   - The `All_Beauty` training interaction matrix is `99.9989%` sparse: `93.8%` of training users (`421,084 / 448,899`) have only 1 interaction, leaving only `22,786 / 78,488` (`29.0%`) training items with at least one positive co-occurring neighbor (`93,835` directed edges).
   - As a result, `2,517 / 6,181` (`40.72%`) warm validation users receive `0` pure Item-Item CF recommendations (`945` due to `< 3.0`-only training ratings, and `1,572` whose positive training items have no co-occurring neighbors), and `72.38%` receive fewer than `10` candidates (`avg = 3.82` recs/user).
2. **Strengths of Item-Item CF:**
   - Extremely fast (`0.22s` fit, `0.043 ms/user` batch scoring) and lightweight (`9.77 MB` total).
   - Produces high-precision co-interaction signals where multi-user overlap exists, making it a valuable collaborative retrieval signal alongside Content-Based V2 and Implicit MF rather than a standalone replacement.
3. **Full data saved in:** `reports/phase-4/item_item_cf_metrics.csv`.
