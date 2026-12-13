# Phase 6: Feature Importance & Interpretability Analysis

Evaluated across `25,000` validation candidates (HistGBDT permutation ROC-AUC importance, `n_repeats=3`), `20,000` validation candidates (Neural ListNet input-gradient saliency), and standardized Logistic Regression coefficients (`reports/phase-6/feature_importance.csv`).

*Caution: Feature importance reflects predictive correlation inside the Stage-1 `K=200` candidate pool, not causal impact.*

---

## 1. Top Ranking Signals by Model Family

### Top 10 Features — HistGBDT Permutation Importance (Validation AUC Drop)

| Rank | Feature | Category | Permutation Importance | Logistic |coef| | Neural Saliency |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `item_train_recency_days` | Item History | **+0.1041** | 1.530 | **0.0600** |
| 2 | `cb_raw_score` | Source Score | **+0.0821** | 1.568 | 0.0323 |
| 3 | `mean_inv_rank` | Source Rank | **+0.0604** | 0.230 | 0.0282 |
| 4 | `item_train_interaction_count` | Item History | **+0.0393** | 0.170 | 0.0250 |
| 5 | `ui_content_profile_sim` | User-Item Affinity | **+0.0281** | 0.291 | 0.0268 |
| 6 | `item_metadata_completeness` | Item Metadata | **+0.0269** | 0.007 | 0.0271 |
| 7 | `als_inv_rank` | Source Rank | **+0.0223** | 0.196 | 0.0275 |
| 8 | `item_log_price` | Item Metadata | **+0.0125** | 0.058 | 0.0325 |
| 9 | `source_count` | Provenance | **+0.0104** | 0.363 | 0.0244 |
| 10 | `user_avg_rating` | User History | **+0.0082** | 0.021 | 0.0445 |

---

## 2. Diagnostic Conclusions

1. **Content & User-Item Similarity Drive Precision**: `cb_raw_score` (`+0.0821` AUC) and cross-pool `ui_content_profile_sim` (`+0.0281` AUC) rank near the top for both `HistGBDT` and `Logistic`, explaining why `weighted_linear` (which weights `cb_inv_rank=0.8` + `ui_content_profile_sim=0.5`) beats unsupervised Phase 5 RRF by +23.6% on Test NDCG@10.
2. **Item Freshness (`item_train_recency_days`) Dominates Temporal Relevance**: Both GBDT (`+0.1041`) and Neural ListNet (`0.0600`) rank item recency #1 overall — products with recent historical reviews in `All_Beauty` are far more likely to stay active and reviewed in the next temporal window than discontinued catalog items.
3. **Collaborative Signals Add Genuine Secondary Lift**: `als_inv_rank` (`+0.0223` AUC), `iicf_raw_score` (`0.0487` Neural saliency), and `source_count` (`+0.0104` AUC) confirm that multi-source collaborative agreement adds useful signal beyond popularity alone.
4. **Popularity Dominance vs Calibration**: Raw `item_train_popularity_score` (`2.461`) and `pop_raw_score` (`1.567`) have large linear weights in unregularized/pointwise fits, causing `logistic_pointwise` to concentrate on head items (`9.88%` long-tail share, `3.31%` catalog coverage), whereas `HistGBDT` penalizes `pop_raw_score` (`-0.0135` perm AUC) once recency, metadata completeness, and content similarity are conditioned on.
5. **Low-Contribution / Zero Features**: `is_fallback` and `item_has_embedding` contribute ~0.0 inside warm-user evaluation pools because virtually all `112,565` enriched products have MiniLM embeddings and warm users rarely trigger cold fallback.
