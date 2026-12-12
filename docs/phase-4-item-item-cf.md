# Phase 4 (Gate 3) — Item-Item Collaborative Filtering

## 1. Overview & Motivation

Item-Item Collaborative Filtering (`ItemItemCFRecommender`, [`src/recommenders/item_item_cf.py`](../src/recommenders/item_item_cf.py)) recommends products frequently co-interacted with by overlapping users in the training split, complementing Content-Based V2 metadata similarity with behavioral co-occurrence signals.

---

## 2. Interaction Matrix & Co-occurrence Computation

- **Input matrix:** Uses the Gate 2 sparse CSR user-item matrix `R` (`448,899 × 78,488`, `395,498` non-zeros under `confidence_weighted` weighting, `8.75 MB`) built strictly from `data/processed/train_interactions.parquet`.
- **Co-occurrence matrix:** Computed via sparse matrix multiplication `C = B.T @ B` where `B = (R > 0)` is binary positive support (`78,488 × 78,488`, `116,448` off-diagonal directed edges in `0.11s`, `1.19 MB`). Dense `78,488 × 78,488` storage (`~49.3 GB`) is never materialized.
- **Self-similarity & thresholding:** Diagonal entries (`row == col`) and edges below `min_cooccurrence` are discarded before computing similarity scores.

---

## 3. Similarity Metrics & Shrinkage

Three sparse similarity formulations are implemented and verified:

1. **Cosine Similarity:** $\text{sim}(i, j) = \frac{R_{:, i} \cdot R_{:, j}}{\|R_{:, i}\|_2 \|R_{:, j}\|_2}$ (with optional shrinkage damping $\frac{c_{ij}}{c_{ij} + \beta}$).
2. **Jaccard Similarity:** $J(i, j) = \frac{c_{ij}}{\text{deg}(i) + \text{deg}(j) - c_{ij}}$ on binary positive support `B`.
3. **Shrinkage-Adjusted Co-occurrence:** $\text{sim}(i, j) = \frac{c_{ij}}{c_{ij} + \beta}$ (`shrinkage` $\beta > 0$).

All metrics guard against zero denominators, clamp/drop non-finite (`NaN`/`inf`) values, and keep only positive similarities (`> 0`).

---

## 4. Top-N Pruning & Complexity

For each item row, neighbors are sorted deterministically by `(-similarity, neighbor_item_id)` and pruned to at most `top_n_neighbors` (`default=50`).

- **Space complexity:** $O(\sum_i \min(\text{nnz}(C_i), N))$ — with `top_n_neighbors=50`, `93,835` directed edges occupy `~1.0 MB` (plus `8.75 MB` for the training interaction matrix = `9.77 MB` total).
- **Training time:** `~0.22s` on `485,976` training interactions.
- **Batch inference complexity:** Sparse `U_batch @ S` over active query histories takes `0.27s` for `6,181` validation users (`0.043 ms/user`).

---

## 5. Personalized Scoring & Similar-Item Retrieval

- **`similar_items(item_id, k=10)`:** Looks up the pruned CSR row for `item_id`, excludes the query item, filters non-finite/non-positive entries, and returns up to `k` item IDs sorted by `(-score, item_id)`. Returns `[]` safely for unknown or isolated items.
- **`recommend(user_id, k=10, history=None)` & `recommend_batch(user_histories, k=10)`:**
  - Builds a sparse user weight vector using Gate 2 `compute_interaction_weight` (or looks up the user's training row when `history is None` for a known user).
  - Scores candidates via `score(candidate) = sum(user_item_weight * item_similarity)` (with optional `normalize_scores=True` Sarwar normalization, which underperformed additive scoring on validation).
  - Excludes all seen items in the user's history, deduplicates candidates, and returns up to `k` positive-score items without padding with globally popular items.

---

## 6. Validation Results (`6,181` Warm Users)

See [`reports/phase-4/item_item_cf_evaluation.md`](../reports/phase-4/item_item_cf_evaluation.md) and [`reports/phase-4/item_item_cf_hyperparameter_tuning.md`](../reports/phase-4/item_item_cf_hyperparameter_tuning.md).

- **Selected configuration:** `confidence_weighted`, `shrinkage_cooccurrence`, `top_n_neighbors=50`, `min_cooccurrence=1`, `shrinkage=10.0`, `normalize_scores=False`.
- **Validation metrics (`K=10`):** `Precision@10=0.000421`, `Recall@10=0.002705`, `NDCG@10=0.002248`, `MAP@10=0.001968`, `MRR=0.002389`, `HitRate@10=0.004045`, `Rec Coverage=59.28%`, `Catalog Coverage=6.53%` (`7,354` items).

---

## 7. Limitations

- **Sparsity ceiling:** Only `29.0%` (`22,786 / 78,488`) of training items have at least one positive co-occurring neighbor, so `40.72%` (`2,517 / 6,181`) of warm validation users receive `0` collaborative candidates (`avg=3.82` recs/user).
- **Cold-start:** Unknown items and zero-history users receive `[]` by design; cold-start fallback is handled separately via Popularity/Hybrid integration in Gate 7.

---

## 8. Reproduction

```bash
# Train and persist the selected Item-Item CF model under data/models/item_item_cf/
uv run python scripts/train_item_item_cf.py

# Run controlled validation sweep and baseline comparison
uv run python scripts/evaluate_item_item_cf.py

# Run tests and lint
uv run pytest tests/test_item_item_cf.py -v
uv run ruff check src tests scripts
```
