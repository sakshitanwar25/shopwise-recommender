from __future__ import annotations

# Stable taxonomy mapping matching Phase 3 product taxonomy + fallback unknown slot.
CATEGORY_TO_ID: dict[str, int] = {
    "Unknown": 0,
    "Other": 1,
    "Hair Care & Styling": 2,
    "Skin Care": 3,
    "Makeup & Cosmetics": 4,
    "Nail Care": 5,
    "Fragrance": 6,
    "Bath & Body": 7,
    "Shaving & Grooming": 8,
    "Tools & Accessories": 9,
    "Oral & Dental Care": 10,
}

# Ordered, leakage-safe Phase 6 ranking feature schema (40 features total).
# Group A: Candidate Source Features (from Phase 5 retrieval, 17 features)
SOURCE_FEATURE_NAMES: tuple[str, ...] = (
    "in_popularity",
    "in_content_based",
    "in_item_item_cf",
    "in_implicit_als",
    "source_count",
    "is_fallback",
    "pop_raw_score",
    "cb_raw_score",
    "iicf_raw_score",
    "als_raw_score",
    "pop_inv_rank",
    "cb_inv_rank",
    "iicf_inv_rank",
    "als_inv_rank",
    "fusion_score",
    "best_inv_rank",
    "mean_inv_rank",
)

# Group B: User Historical Features (strictly from interactions <= cutoff, 7 features)
USER_FEATURE_NAMES: tuple[str, ...] = (
    "user_history_len",
    "user_positive_count",
    "user_positive_ratio",
    "user_avg_rating",
    "user_rating_std",
    "user_recency_days",
    "user_category_diversity",
)

# Group C: Item Historical + Safe Catalog Metadata Features (10 features)
ITEM_FEATURE_NAMES: tuple[str, ...] = (
    "item_train_interaction_count",
    "item_train_positive_count",
    "item_train_avg_rating",
    "item_train_popularity_score",
    "item_train_recency_days",
    "item_price_available",
    "item_log_price",
    "item_metadata_completeness",
    "item_has_embedding",
    "item_category_id",
)

# Group D: User-Item Interaction & Affinity Features (6 features)
INTERACTION_FEATURE_NAMES: tuple[str, ...] = (
    "ui_category_match",
    "ui_category_affinity_share",
    "ui_content_profile_sim",
    "ui_als_dot_score",
    "ui_cb_x_pop",
    "ui_multi_source_agreement",
)

FEATURE_NAMES: tuple[str, ...] = (
    *SOURCE_FEATURE_NAMES,
    *USER_FEATURE_NAMES,
    *ITEM_FEATURE_NAMES,
    *INTERACTION_FEATURE_NAMES,
)

CATEGORICAL_FEATURE_NAMES: frozenset[str] = frozenset({"item_category_id"})
FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
N_FEATURES: int = len(FEATURE_NAMES)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "in_popularity": "1.0 if retrieved by PopularityCandidateGenerator else 0.0",
    "in_content_based": "1.0 if retrieved by ContentBasedCandidateGenerator else 0.0",
    "in_item_item_cf": "1.0 if retrieved by ItemItemCFCandidateGenerator else 0.0",
    "in_implicit_als": "1.0 if retrieved by ImplicitALSCandidateGenerator else 0.0",
    "source_count": "Number of distinct Phase 5 sources retrieving this item",
    "is_fallback": "1.0 if item was injected solely via cold-start popularity fallback",
    "pop_raw_score": "Raw time-decayed Popularity score (0.0 if not retrieved)",
    "cb_raw_score": "Raw ContentBased cosine similarity score (0.0 if not retrieved)",
    "iicf_raw_score": "Raw ItemItemCF score (0.0 if not retrieved)",
    "als_raw_score": "Raw ImplicitALS latent score (0.0 if not retrieved)",
    "pop_inv_rank": "1 / rank inside Popularity pool (0.0 if absent)",
    "cb_inv_rank": "1 / rank inside ContentBased pool (0.0 if absent)",
    "iicf_inv_rank": "1 / rank inside ItemItemCF pool (0.0 if absent)",
    "als_inv_rank": "1 / rank inside ImplicitALS pool (0.0 if absent)",
    "fusion_score": "Phase 5 merged fusion score (RRF / normalized score)",
    "best_inv_rank": "Maximum 1 / rank across all retrieving sources",
    "mean_inv_rank": "Mean 1 / rank across all retrieving sources",
    "user_history_len": "Total count of user past interactions",
    "user_positive_count": "Count of user past positive interactions (rating >= 3.0)",
    "user_positive_ratio": "Fraction of user past interactions with rating >= 3.0",
    "user_avg_rating": "Mean rating of user past interactions (NaN if empty)",
    "user_rating_std": "Standard deviation of user past ratings (0.0 if < 2)",
    "user_recency_days": "Days between user last past interaction and reference time (NaN if empty)",
    "user_category_diversity": "Distinct non-Other categories in user past history",
    "item_train_interaction_count": "Historical interaction count strictly from past split",
    "item_train_positive_count": "Historical positive (rating >= 3.0) count from past split",
    "item_train_avg_rating": "Historical mean rating from past split (NaN if unseen)",
    "item_train_popularity_score": "Historical time-decayed weighted popularity score",
    "item_train_recency_days": "Days since item last historical interaction (NaN if unseen)",
    "item_price_available": "1.0 if positive numeric catalog price exists else 0.0",
    "item_log_price": "log1p(price) when positive catalog price exists else NaN",
    "item_metadata_completeness": "Fraction of non-empty title/description/features/details fields",
    "item_has_embedding": "1.0 if product has a precomputed MiniLM embedding vector",
    "item_category_id": "Encoded integer ID for product inferred_category",
    "ui_category_match": "1.0 if candidate category matches a non-Other user positive category",
    "ui_category_affinity_share": "Share of user positive category events matching candidate category",
    "ui_content_profile_sim": "Cosine similarity between user positive MiniLM profile and candidate item",
    "ui_als_dot_score": "Exact HKV dot product user_factor @ item_factor when both active else 0.0",
    "ui_cb_x_pop": "Multiplicative interaction cb_inv_rank * pop_inv_rank",
    "ui_multi_source_agreement": "1.0 if source_count >= 2 else 0.0",
}
