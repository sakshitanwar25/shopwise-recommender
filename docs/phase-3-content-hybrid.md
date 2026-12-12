# Phase 3 — Content-Based, Hybrid & Category-Aware Recommendations

## 1. Objective

Improve upon the non-personalized Popularity baseline by introducing:

1. Enriched item metadata and semantic text embeddings (`ContentBasedRecommender` V2).
2. A `HybridRecommender` combining personalized content similarity with popularity fallback.
3. A validated product category taxonomy (`inferred_category`) integrated into `PopularityRecommender` and `HybridRecommender` for category-aware fallback and cold-start context support.

---

## 2. System Components Implemented

### Metadata Enrichment & Product Taxonomy
- [`scripts/enrich_items.py`](../scripts/enrich_items.py) & [`scripts/add_item_categories.py`](../scripts/add_item_categories.py): Joined `items.parquet` (`112,565` items) with `meta_All_Beauty.jsonl.gz` and persisted `inferred_category` into `data/processed/enriched_items.parquet` (`112,565` rows, `12` columns, `65,643` classified beauty items / `58.32%` coverage).
- [`src/features/categories.py`](../src/features/categories.py): Shared rule-based title classifier (`classify_product`, `infer_category`, `load_item_categories`) refined against the 100-item manual review (`reports/phase-3/category_validation_report.md`).

### Semantic Embeddings & Content-Based V2
- [`src/features/item_embeddings.py`](../src/features/item_embeddings.py): Encodes enriched product text (`product_title`, `main_category`, `product_features`, `product_description`, cleaned `product_details`) using `all-MiniLM-L6-v2` into `data/processed/item_embeddings_v2.parquet` (`112,565 × 384`, `float32`, unit L2-normalized).
- [`src/recommenders/content_based.py`](../src/recommenders/content_based.py): Builds recency-weighted (`decay_rate=0.001`) and rating-weighted (`>=4 -> 2.0`, `>=3 -> 0.5`, `<3 -> 0.0`, `None -> 1.0`) user profiles, scores unseen items via dot product, and supports both `recommend()` and chunked `recommend_batch(batch_size=64)`.

### Category-Aware Popularity & Hybrid Recommender
- [`src/recommenders/popularity.py`](../src/recommenders/popularity.py):
  - Fixed `recommend()` to terminate early once `k` unseen items are collected instead of scanning all `~78K` ranked items per user.
  - Prioritizes category-specific popularity when `context={"category": ...}` matches a known category, and fills any remaining slots (or falls back completely on unknown/empty categories) from global popularity without duplicates or seen items.
- [`src/recommenders/hybrid.py`](../src/recommenders/hybrid.py):
  - Supports both single-user `recommend()` and `recommend_batch()` through a single unified execution path.
  - Combines Content-Based V2 recommendations with Category-Aware Popularity fallback (using explicit `context["category"]` when supplied, or inferring preferred non-`Other` category from positive/neutral history).
  - Excludes previously seen items and duplicates.

---

## 3. Offline Evaluation Results (`K = 10`)

Evaluated on the chronological temporal splits (`train`: 485,976; `validation`: 104,138; `test`: 104,138) using [`src/evaluation/evaluator.py`](../src/evaluation/evaluator.py):

| Model | Split | Users | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR | HitRate@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity (legacy unweighted, `docs/popularity-baseline.md`) | Validation | 6,181 | 0.000841 | 0.007981 | 0.003638 | 0.002307 | 0.002497 | 0.008413 |
| Popularity (time-decayed rating-weighted, `scripts/evaluate_popularity.py`) | Validation | 6,181 | 0.001213 | 0.011541 | 0.005921 | 0.004163 | 0.004309 | 0.012134 |
| Popularity (time-decayed rating-weighted, `scripts/evaluate_popularity.py`) | Test | 4,920 | 0.000508 | 0.004878 | 0.002820 | 0.002162 | 0.002195 | 0.005081 |
| Content-Based V2 (`all-MiniLM-L6-v2`) | Validation | 6,181 | 0.001537 | 0.012787 | 0.008735 | 0.007128 | 0.008278 | 0.015046 |
| Content-Based V2 (`all-MiniLM-L6-v2`) | Test | 4,920 | 0.000854 | 0.007805 | 0.005893 | 0.005188 | 0.005452 | 0.008130 |
| **Hybrid (Content V2 + Category-Aware Popularity)** | Validation | 6,181 | **0.001747** | **0.014809** | **0.009813** | **0.007919** | **0.009083** | **0.017149** |
| **Hybrid (Content V2 + Category-Aware Popularity)** | Test | 4,920 | **0.000935** | **0.008618** | **0.006404** | **0.005601** | **0.005866** | **0.008943** |

### Key Observations
- On **Validation**, Hybrid improves over time-decayed Popularity by **+44.0% Precision@10** and **+65.7% NDCG@10**, and improves over Content-Based V2 by **+13.7% Precision@10** and **+12.4% NDCG@10**.
- On **Test**, Hybrid improves over time-decayed Popularity by **+84.1% Precision@10** and **+127.1% NDCG@10**, and improves over Content-Based V2 by **+9.5% Precision@10** and **+8.7% NDCG@10**.
- Integrating category-aware popularity preserves the exact aggregate warm-start metrics because all `5,236` users with positive profiles receive 10 content recommendations, while the `945` fallback users in validation have only negative (`< 3`) training ratings and intentionally fall back to global popularity rather than disliked categories.

---

## 4. Cold-Start & Quality Audit Verification

- **True Cold-Start (`scripts/evaluate_cold_start.py`, `reports/phase-3/cold_start_evaluation.csv`):**
  - `100 / 100` synthetic zero-history users received `10` valid unique catalog items (`0` duplicates, `0` invalid IDs).
  - Without category context, all `100` users receive the global top-10 popular items (`1` unique list, `0.0089%` catalog coverage).
  - With category context (`Hair Care & Styling`, `Skin Care`, `Nail Care`, `Unknown Category`), `HybridRecommender.recommend()` returns `4 / 4` distinct Top-10 lists tailored to each requested category and falls back to global popularity for `Unknown Category`.
- **Quality Audit (`scripts/audit_hybrid_recommendations.py`):**
  - Refactored to invoke `HybridRecommender` directly instead of duplicating logic.
  - `5 / 5` sampled validation users passed seen-item exclusion (`0` overlaps), duplicate exclusion (`0` duplicates), and single-user vs. batch parity (`5 / 5`).
- **Automated Tests & Linting:**
  - `uv run ruff check src tests scripts`: `All checks passed!`
  - `uv run pytest -v`: `65 passed` (including `tests/test_categories.py`, `tests/test_content_based.py`, `tests/test_hybrid.py`, `tests/test_popularity.py`, `tests/test_metrics.py`, `tests/test_splits.py`, `tests/test_validation.py`).

---

## 5. Limitations & Next Steps

- **Warm-start-only evaluator:** `src/evaluation/evaluator.py` excludes users without training history; cold-start behavior is verified via `scripts/evaluate_cold_start.py` rather than the main temporal split loop.
- **No collaborative signal yet:** Content-Based V2 relies solely on metadata similarity and does not capture user-user / item-item co-interaction patterns.
- **Next (Phase 4):** Collaborative filtering baseline (item-KNN / matrix factorization), multi-source candidate generation, and a learned two-stage ranking model.
