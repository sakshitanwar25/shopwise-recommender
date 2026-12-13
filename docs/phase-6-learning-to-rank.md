# Phase 6: Learning-to-Rank (LTR) Documentation

## 1. Objectives & Motivation

Stage-1 multi-source candidate generation (Phase 5) optimizes **recall and catalog coverage** across `112,565` products, surfacing up to `200–500` heterogeneous candidates from popularity, content similarity, sparse co-occurrence, and implicit ALS. Unsupervised Reciprocal Rank Fusion (`RRF`) combines those lists using only intra-source ranks and cannot exploit rich historical user features, item freshness, price/metadata signals, or cross-source user-item affinities.

Phase 6 adds **Stage-2 Learning-to-Rank (LTR)** to order each user's candidate pool by estimated relevance:
- Learn or combine cross-source, user, item, and interaction features.
- Optimize ranking quality metrics directly (ListNet / Pairwise NDCG / Tree GBDT).
- Integrate cleanly with Phase 5 via `RankedRecommendationEngine` with sub-7ms single-user ranking overhead.

---

## 2. Ranking Fundamentals: NDCG, GBDT, and ListNet / Pairwise LTR

- **Normalized Discounted Cumulative Gain (`NDCG@K`)**:
  $$\text{DCG@K} = \sum_{r=1}^{K} \frac{\text{rel}_r}{\log_2(r + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$
  where $\text{rel}_r$ is the ground-truth relevance of the item placed at rank $r$.
- **Gradient Boosted Trees (`HistGBDTRanker`)**: Implemented via `sklearn.ensemble.HistGradientBoostingClassifier` (the same histogram-binning family as LightGBM, with native missing-value routing, integer category splits, L2 regularization, and internal validation early stopping; `lightgbm` is not installed in the preserved `.venv`).
- **Listwise & Pairwise Neural LTR (`NeuralLTRRanker`)**: Implemented in PyTorch over contiguous user query groups:
  - **ListNet** minimizes cross-entropy between target relevance softmax $\text{softmax}(y_g)$ and predicted score softmax $\text{softmax}(s_g)$ per user group $g$.
  - **Pairwise-NDCG** optimizes gain-weighted logistic pairs $(2^{y_+} - 1)\log(1 + \exp(-(s_+ - s_-)))$ between positive and negative items within each user group, with early stopping directly on validation `NDCG@10`.

---

## 3. Feature Schema (`40` Features — Zero Target Leakage)

Canonical feature order is enforced in `src/ranking/feature_schema.py`:
1. **Candidate Source Features (`17`)**: `in_popularity`, `in_content_based`, `in_item_item_cf`, `in_implicit_als`, `source_count`, `is_fallback`, `pop_raw_score`, `cb_raw_score`, `iicf_raw_score`, `als_raw_score`, `pop_inv_rank`, `cb_inv_rank`, `iicf_inv_rank`, `als_inv_rank`, `fusion_score`, `best_inv_rank`, `mean_inv_rank`.
2. **User Historical Features (`7`, past window only)**: `user_history_len`, `user_positive_count`, `user_positive_ratio`, `user_avg_rating`, `user_rating_std`, `user_recency_days`, `user_category_diversity`.
3. **Item Features (`10`, past window + safe static metadata)**: `item_train_interaction_count`, `item_train_positive_count`, `item_train_avg_rating`, `item_train_popularity_score`, `item_train_recency_days`, `item_price_available`, `item_log_price` (`NaN` for `84.3%` unpriced items), `item_metadata_completeness`, `item_has_embedding`, `item_category_id`. Note: aggregate `average_rating` / `rating_number` from `enriched_items.parquet` are deliberately excluded to prevent future review leakage.
4. **User-Item Interaction Features (`6`)**: `ui_category_match`, `ui_category_affinity_share`, vectorized `ui_content_profile_sim` (computed across all pool candidates), vectorized `ui_als_dot_score`, `ui_cb_x_pop`, `ui_multi_source_agreement`.

---

## 4. Leakage-Safe Dataset Construction & Negative Sampling

To train a Stage-2 ranker without leaking `validation` or `test`:
- `train_interactions.parquet` (`485,976` rows) was sorted chronologically and sub-split `75/25` into `train_base` (`364,482` rows) and `train_target` (`121,494` rows), yielding `5,315` warm users.
- Base retrievers (`Popularity`, `ItemItemCF`, `ImplicitALS`) and `HistoricalStatisticsStore` were fit **strictly on `train_base`** to generate `K=200` `rrf_weighted_k60` pools for `train_target` evaluation (`316` query groups with >=1 retrieved positive, `19,287` rows, `327` positives).
- **Relevance Labels**: `graded_rating` maps `rating >= 4.5 -> 3`, `>= 3.5 -> 2`, `>= 3.0 -> 1`, `< 3.0` / unobserved `-> 0`. Unobserved candidates represent implicit missing exposure rather than confirmed dislike.
- **Negative Sampling**: `sample_group_candidates` keeps 100% of positive items per group and samples up to `60` negatives (`50%` top-ranked hard negatives, `50%` random pool negatives) with fixed seed `42`.
- **Validation (`6,181` groups, `1,236,200` rows) & Test (`4,920` groups, `984,000` rows)** keep full `K=200` candidate pools untouched using strictly full-`train` histories and models.

---

## 5. Summary of Results, Cold-Start & Limitations

- Full metrics: [ranking_evaluation.md](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/reports/phase-6/ranking_evaluation.md) and [feature_importance_analysis.md](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/reports/phase-6/feature_importance_analysis.md).
- **Stage-2 Lift (`NDCG@10`)**: `weighted_linear` reaches `0.011241` on Val (**+29.75%** vs Phase 5 `0.008664`) and `0.007161` on Test (**+23.64%** vs Phase 5 `0.005792`). Among supervised ML models, regularized `hist_gbdt_ltr` generalizes best on Test (`0.006419`, **+10.84%** NDCG@10, **+26.46%** MAP@10), whereas `neural_ltr` won Validation (`0.008947`) before slightly overfitting the small `316`-group internal split (`0.005686` on Test).
- **Cold-Start Safety**: `RankedRecommendationEngine` uses `cold_start_policy="preserve_phase5"`, falling back cleanly to Phase 5 fusion order on zero-history users, empty pools, or runtime ranker failures.
- **Latency**: Stage-2 feature extraction (`3.89 ms`) + ranker inference (`2.25 ms`) adds just **`6.14 ms/user`** sequentially and achieves **`65.01 users/sec` (`15.38 ms/user`) end-to-end in batch mode**.
- **Limitations**:
  1. Stage-1 recall ceiling (`6.71%` Val / `4.76%` Test @200) caps absolute Stage-2 metrics.
  2. Internal chronological `train_base -> train_target` yields only `316` positive-hit query groups due to extreme beauty dataset sparsity (`93.8%` single-interaction users), limiting deep neural LTR capacity.
  3. `lightgbm` was not installed so histogram GBDT used scikit-learn without a native pairwise/LambdaRank split criterion.

---

## 6. Reproduction Commands

```bash
# 1. Build leakage-safe train / validation / test grouped ranking datasets
uv run python -u -m scripts.build_ranking_dataset

# 2. Tune, train, compare baselines/ML rankers on validation & test, compute feature importance
uv run python -u -m scripts.train_and_evaluate_ranker

# 3. Benchmark end-to-end Phase 5 + Phase 6 inference latency and memory
uv run python -u -m scripts.benchmark_ranking

# 4. Run full automated test suite and lint checks
uv run ruff check src tests scripts
uv run pytest -v
```
