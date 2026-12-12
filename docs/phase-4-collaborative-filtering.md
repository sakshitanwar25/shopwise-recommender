# Phase 4 — Collaborative Filtering Overview

## 1. What Collaborative Filtering Adds to ShopWise

Collaborative filtering (CF) learns user-item behavioral patterns directly from historical interactions rather than product text. While Phase 3 `ContentBasedRecommender` matches metadata semantics (`all-MiniLM-L6-v2`), Phase 4 CF models discover co-interaction and latent preference relationships across `448,899` users and `78,488` items for downstream multi-source candidate generation in Phase 5.

---

## 2. Phase 4 Architecture

1. **Interaction Matrix Engineering ([`src/features/interaction_matrix.py`](../src/features/interaction_matrix.py)):**
   - Sparse `scipy.sparse.csr_matrix` (`float32`) built strictly from `train_interactions.parquet` (`485,976` rows, `485,783` unique pairs) with deterministic sorted `int64` ID mappings and persistence (`save`/`load`).
   - Compares `binary` (`485,783` nnz), `positive_only` (`395,498` nnz, `rating >= 3.0`), and selected **`confidence_weighted`** (`395,498` nnz, `>= 4.0 -> 2.0`, `>= 3.0 -> 0.5`, `< 3.0 -> 0.0`, duplicates summed, `8.75 MB`).
2. **Item-Item Collaborative Filtering ([`src/recommenders/item_item_cf.py`](../src/recommenders/item_item_cf.py)):**
   - Sparse co-occurrence (`B.T @ B`) with `cosine`, `jaccard`, and **`shrinkage_cooccurrence`** (`cooc / (cooc + shrinkage)`), deterministic Top-50 neighbor pruning (`93,835` edges, `9.77 MB`, `0.24s` fit), `similar_items()`, `recommend()`, and `recommend_batch()`.
   - Detailed guide: [`docs/phase-4-item-item-cf.md`](./phase-4-item-item-cf.md).
3. **User-User CF Feasibility ([`docs/phase-4-user-user-cf.md`](./phase-4-user-user-cf.md)):**
   - Benchmarked query-time sparse User-User CF on 300 stratified validation users ([`scripts/benchmark_user_user_cf.py`](../scripts/benchmark_user_user_cf.py)) and **rejected full implementation** because `93.80%` of training users have degree `1` (`~5%` coverage at `min_overlap >= 2`, degree-1 clone trap at `min_overlap = 1`, `12×–26×` slower latency than Item-Item CF).
4. **Implicit Matrix Factorization — HKV ALS ([`src/recommenders/implicit_mf.py`](../src/recommenders/implicit_mf.py)):**
   - Exact Hu-Koren-Volinsky Weighted Implicit ALS (`factors=64`, `regularization=0.1`, `alpha=40.0`, `iterations=15`, `183.16s` fit, `137.51 MB`) with Sherman-Morrison `deg=1` acceleration, dense numerical reference verification, and fallback integration.
   - BPR-MF was benchmarked on PyTorch CPU ([`scripts/benchmark_bpr.py`](../scripts/benchmark_bpr.py)) and rejected due to degree-1 overfitting and weaker validation ranking than HKV ALS.
   - Detailed guide: [`docs/phase-4-implicit-matrix-factorization.md`](./phase-4-implicit-matrix-factorization.md).

---

## 3. Unified Evaluation Summary (`K = 10`)

Full tables and CSV: [`reports/phase-4/collaborative_filtering_evaluation.md`](../reports/phase-4/collaborative_filtering_evaluation.md) and [`reports/phase-4/collaborative_filtering_metrics.csv`](../reports/phase-4/collaborative_filtering_metrics.csv).

| Model | Split | Users | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | Rec Cov | Cat Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `popularity_baseline` | Val | 6,181 | 0.001213 | 0.011541 | 0.005921 | 0.004163 | 0.004309 | 100.00% | 0.01% |
| `content_based_v2` | Val | 6,181 | 0.001537 | 0.012787 | 0.008735 | 0.007128 | 0.008278 | 84.71% | 25.59% |
| **`phase3_hybrid`** | Val | 6,181 | **0.001747** | **0.014809** | **0.009813** | **0.007919** | **0.009083** | **100.00%** | **25.59%** |
| `item_item_cf` | Val | 6,181 | 0.000421 | 0.002705 | 0.002248 | 0.001968 | 0.002389 | 59.28% | 6.53% |
| `implicit_als` | Val | 6,181 | 0.000356 | 0.002854 | 0.002151 | 0.001834 | 0.002187 | 84.71% | 1.71% |
| `implicit_als_with_pop_fallback` | Val | 6,181 | 0.000566 | 0.004876 | 0.003229 | 0.002626 | 0.002992 | 100.00% | 1.71% |
| `popularity_baseline` | Test | 4,920 | 0.000508 | 0.004878 | 0.002820 | 0.002162 | 0.002195 | 100.00% | 0.01% |
| `content_based_v2` | Test | 4,920 | 0.000854 | 0.007805 | 0.005893 | 0.005188 | 0.005452 | 83.80% | 21.98% |
| **`phase3_hybrid`** | Test | 4,920 | **0.000935** | **0.008618** | **0.006404** | **0.005601** | **0.005866** | **100.00%** | **21.99%** |
| `item_item_cf` | Test | 4,920 | 0.000203 | 0.001768 | 0.001021 | 0.000755 | 0.000880 | 58.19% | 5.83% |
| `implicit_als` | Test | 4,920 | 0.000346 | 0.002919 | 0.001468 | 0.000997 | 0.001056 | 83.80% | 1.60% |
| `implicit_als_with_pop_fallback` | Test | 4,920 | 0.000427 | 0.003732 | 0.001980 | 0.001410 | 0.001469 | 100.00% | 1.60% |

---

## 4. Cold-Start Strategy & Reproduction

- Standalone CF models intentionally return `[]` for cold-start and negative-only (`< 3.0`) users; production serving pairs CF candidates with `ContentBasedRecommender` + Category-Aware `PopularityRecommender` (`reports/phase-4/cold_start_analysis.md`).

```bash
uv run python scripts/build_interaction_matrix.py
uv run python scripts/train_item_item_cf.py
uv run python scripts/train_implicit_als.py
uv run python scripts/evaluate_collaborative_filtering.py
uv run pytest -v
uv run ruff check src tests scripts
```
