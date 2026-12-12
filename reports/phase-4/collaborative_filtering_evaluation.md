# Phase 4 — Collaborative Filtering Evaluation Summary (Validation & Test)

## 1. Evaluation Protocol

- **Script:** [`scripts/evaluate_collaborative_filtering.py`](../../scripts/evaluate_collaborative_filtering.py)
- **Full Metrics CSV:** [`reports/phase-4/collaborative_filtering_metrics.csv`](./collaborative_filtering_metrics.csv)
- **Fairness & Leakage Guarantees:**
  - All models were fitted strictly on `train_interactions.parquet` (`485,976` rows).
  - Hyperparameter selection (`ItemItemCF` and `ImplicitALS`) was completed solely on `validation_interactions.parquet`.
  - `test_interactions.parquet` was evaluated once after model selection.
  - All compared models used the exact same warm-start eligible user populations (`6,181` validation users, `4,920` test users), verified for exact parity against [`src/evaluation/evaluator.py`](../../src/evaluation/evaluator.py).

---

## 2. Validation Comparison (`6,181` Warm Users; `91,783` Cold-Start Excluded)

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | HR@10 | Cat Cov (Full) | Rec Cov | Zero-Rec Users | Latency (ms/u) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `popularity_baseline` | 0.001424 | 0.006849 | 0.004339 | 0.001213 | 0.011541 | 0.005921 | 0.004163 | 0.004309 | 0.012134 | 0.01% | 100.00% | 0 | 0.007 |
| `content_based_v2` | 0.002556 | 0.010895 | 0.008146 | 0.001537 | 0.012787 | 0.008735 | 0.007128 | 0.008278 | 0.015046 | 25.59% | 84.71% | 945 | 8.530 |
| **`phase3_hybrid`** | **0.002783** | **0.012027** | **0.008921** | **0.001747** | **0.014809** | **0.009813** | **0.007919** | **0.009083** | **0.017149** | **25.59%** | **100.00%** | **0** | 6.794 |
| `item_item_cf` | 0.000647 | 0.002458 | 0.002179 | 0.000421 | 0.002705 | 0.002248 | 0.001968 | 0.002389 | 0.004045 | 6.53% | 59.28% | 2,517 | 0.061 |
| `implicit_als` | 0.000615 | 0.002579 | 0.002082 | 0.000356 | 0.002854 | 0.002151 | 0.001834 | 0.002187 | 0.003559 | 1.71% | 84.71% | 945 | 0.616 |
| `implicit_als_with_pop_fallback` | 0.000841 | 0.003711 | 0.002857 | 0.000566 | 0.004876 | 0.003229 | 0.002626 | 0.002992 | 0.005663 | 1.71% | 100.00% | 0 | 0.608 |

---

## 3. Held-Out Test Comparison (`4,920` Warm Users; `93,244` Cold-Start Excluded)

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | HR@10 | Cat Cov (Full) | Rec Cov | Zero-Rec Users | Latency (ms/u) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `popularity_baseline` | 0.000854 | 0.004167 | 0.002595 | 0.000508 | 0.004878 | 0.002820 | 0.002162 | 0.002195 | 0.005081 | 0.01% | 100.00% | 0 | 0.006 |
| `content_based_v2` | 0.001545 | 0.006992 | 0.005638 | 0.000854 | 0.007805 | 0.005893 | 0.005188 | 0.005452 | 0.008130 | 21.98% | 83.80% | 797 | 6.026 |
| **`phase3_hybrid`** | **0.001707** | **0.007805** | **0.006150** | **0.000935** | **0.008618** | **0.006404** | **0.005601** | **0.005866** | **0.008943** | **21.99%** | **100.00%** | **0** | 6.358 |
| `item_item_cf` | 0.000244 | 0.001118 | 0.000790 | 0.000203 | 0.001768 | 0.001021 | 0.000755 | 0.000880 | 0.002033 | 5.83% | 58.19% | 2,057 | 0.056 |
| `implicit_als` | 0.000407 | 0.002033 | 0.001163 | 0.000346 | 0.002919 | 0.001468 | 0.000997 | 0.001056 | 0.003455 | 1.60% | 83.80% | 797 | 0.730 |
| `implicit_als_with_pop_fallback` | 0.000569 | 0.002846 | 0.001675 | 0.000427 | 0.003732 | 0.001980 | 0.001410 | 0.001469 | 0.004268 | 1.60% | 100.00% | 0 | 0.560 |

---

## 4. Analytical Conclusions

1. **Between Phase 4 CF Models (`ImplicitALS` vs. `ItemItemCF`):**
   - On Validation, `ItemItemCF` (`0.002248` NDCG@10) and `ImplicitALS` (`0.002151` NDCG@10) achieve comparable ranking quality, while `ImplicitALS` achieves higher `Recall@10` (`0.002854` vs `0.002705`) and much higher user coverage (`84.71%` vs `59.28%`).
   - On the harder held-out **Test** split (longer temporal gap from training, only `28.27%` warm items), **`ImplicitALS` clearly outperforms `ItemItemCF`**: **+70.4% Precision@10**, **+65.1% Recall@10**, **+43.8% NDCG@10**, and **+25.6 percentage points higher user coverage** (`83.80%` vs `58.19%`).
2. **Why Phase 3 Hybrid Outperforms Standalone CF Here:**
   - Because `93.8%` of training users have degree `1` and `71.7%` of test items never appeared in training, standalone CF lacks collaborative paths for cold/new items and thin user histories. Content-Based V2 (`all-MiniLM-L6-v2` embeddings) scores all `112,565` catalog items regardless of training interactions.
   - Phase 4 CF (`ImplicitALS` + `ItemItemCF`) therefore serves as a complementary **collaborative candidate generator** (`< 0.8 ms/user`) to fuse with Content-Based V2 and Popularity inside a Phase 5 multi-source ranker.
3. **Not Implemented (Evidence-Based Rejections):**
   - **User-User CF (Gate 4):** Rejected due to `79.28%` warm validation users having `<= 1` positive interaction and `12×–26×` higher latency (`reports/phase-4/user_user_cf_feasibility.md`).
   - **BPR-MF (Gate 5G):** Rejected after overfitting degree-1 interactions and trailing ALS on bounded validation (`reports/phase-4/bpr_feasibility.md`).
