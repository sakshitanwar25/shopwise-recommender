from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from src.candidate_generation.base import extract_item_id
from src.candidate_generation.schemas import MergedCandidate
from src.ranking.feature_schema import (
    CATEGORY_TO_ID,
    FEATURE_INDEX,
    FEATURE_NAMES,
    N_FEATURES,
)
from src.recommenders.popularity import PopularityRecommender

DEFAULT_DECAY_RATE = 0.001


@dataclass(frozen=True, slots=True)
class ItemStaticMeta:
    """Leakage-free static catalog metadata for one product."""

    category: str
    category_id: int
    price_available: float
    log_price: float
    metadata_completeness: float


@dataclass(frozen=True, slots=True)
class ItemHistoricalStats:
    """Strictly past-window interaction statistics for one product."""

    interaction_count: int
    positive_count: int
    avg_rating: float
    popularity_score: float
    recency_days: float


@dataclass(frozen=True, slots=True)
class UserHistoricalStats:
    """Strictly past-window interaction summary for one user."""

    history_len: int
    positive_count: int
    positive_ratio: float
    avg_rating: float
    rating_std: float
    recency_days: float
    category_counts: dict[str, int]
    positive_total_cat_events: int
    distinct_categories: int


def load_static_item_metadata(
    items_path: str | Any = "data/processed/enriched_items.parquet",
) -> dict[int, ItemStaticMeta]:
    """Load strictly non-target-leaking static item attributes from catalog parquet."""
    df = pl.read_parquet(items_path).select(
        [
            "item_id",
            "title",
            "product_description",
            "product_features",
            "product_details",
            "price",
            "inferred_category",
        ]
    )
    meta: dict[int, ItemStaticMeta] = {}
    for row in df.to_dicts():
        iid = int(row["item_id"])
        cat = str(row.get("inferred_category") or "Other").strip() or "Other"
        cat_id = CATEGORY_TO_ID.get(cat, CATEGORY_TO_ID["Unknown"])
        raw_price = row.get("price")
        if raw_price is not None and math.isfinite(float(raw_price)) and float(raw_price) > 0.0:
            price_avail = 1.0
            log_price = float(math.log1p(float(raw_price)))
        else:
            price_avail = 0.0
            log_price = float("nan")

        non_empty = 0
        for field_name in (
            "title",
            "product_description",
            "product_features",
            "product_details",
        ):
            val = row.get(field_name)
            if val is not None and str(val).strip():
                non_empty += 1
        completeness = non_empty / 4.0
        meta[iid] = ItemStaticMeta(
            category=cat,
            category_id=cat_id,
            price_available=price_avail,
            log_price=log_price,
            metadata_completeness=completeness,
        )
    return meta


class HistoricalStatisticsStore:
    """Stores strictly historical user and item stats computed from a past window."""

    def __init__(
        self,
        *,
        reference_time: datetime | None,
        item_stats: dict[int, ItemHistoricalStats],
        user_stats: dict[int, UserHistoricalStats],
        item_categories: Mapping[int, str],
        min_positive_rating: float = 3.0,
        decay_rate: float = DEFAULT_DECAY_RATE,
    ) -> None:
        self.reference_time = reference_time
        self.item_stats = item_stats
        self.user_stats = user_stats
        self.item_categories = dict(item_categories)
        self.min_positive_rating = min_positive_rating
        self.decay_rate = decay_rate

    @classmethod
    def from_interactions(
        cls,
        interactions: Iterable[Mapping[str, object]],
        *,
        item_categories: Mapping[int, str] | None = None,
        min_positive_rating: float = 3.0,
        decay_rate: float = DEFAULT_DECAY_RATE,
        track_user_ids: set[int] | None = None,
    ) -> HistoricalStatisticsStore:
        """Compute historical user/item stats in a streaming pass over past interactions."""
        cats = dict(item_categories) if item_categories is not None else {}
        rows = list(interactions)
        if not rows:
            return cls(
                reference_time=None,
                item_stats={},
                user_stats={},
                item_categories=cats,
                min_positive_rating=min_positive_rating,
                decay_rate=decay_rate,
            )

        timestamps = [
            row["event_ts"]
            for row in rows
            if isinstance(row.get("event_ts"), datetime)
        ]
        reference_time = max(timestamps) if timestamps else None

        # Item accumulators: [count, pos_count, r_count, r_sum, pop_score, last_ts]
        item_acc: dict[int, list[Any]] = {}
        # User accumulators (filtered to track_user_ids when provided to save memory):
        user_acc: dict[int, list[Any]] = {}

        for row in rows:
            uid = int(row["user_id"])
            iid = int(row["item_id"])
            event_type = str(row.get("event_type", "review"))
            raw_rating = row.get("rating")
            rating = float(raw_rating) if raw_rating is not None else None
            is_pos = rating is None or rating >= min_positive_rating
            event_ts = row.get("event_ts")

            if reference_time is not None and isinstance(event_ts, datetime):
                age_days = max((reference_time - event_ts).total_seconds() / 86_400.0, 0.0)
            else:
                age_days = 0.0

            pop_w = PopularityRecommender._get_weight(event_type, rating)
            pop_inc = pop_w * math.exp(-decay_rate * age_days) if pop_w > 0 else 0.0

            i_entry = item_acc.get(iid)
            if i_entry is None:
                item_acc[iid] = [
                    1,
                    1 if is_pos else 0,
                    1 if rating is not None else 0,
                    rating if rating is not None else 0.0,
                    pop_inc,
                    age_days,  # track min age_days (most recent interaction)
                ]
            else:
                i_entry[0] += 1
                if is_pos:
                    i_entry[1] += 1
                if rating is not None:
                    i_entry[2] += 1
                    i_entry[3] += rating
                i_entry[4] += pop_inc
                i_entry[5] = min(i_entry[5], age_days)

            if track_user_ids is None or uid in track_user_ids:
                cat = cats.get(iid, "Other")
                u_entry = user_acc.get(uid)
                if u_entry is None:
                    cat_counter: Counter[str] = Counter()
                    if is_pos and cat and cat != "Other":
                        cat_counter[cat] += 1
                    user_acc[uid] = [
                        1,
                        1 if is_pos else 0,
                        1 if rating is not None else 0,
                        rating if rating is not None else 0.0,
                        (rating * rating) if rating is not None else 0.0,
                        age_days,
                        cat_counter,
                    ]
                else:
                    u_entry[0] += 1
                    if is_pos:
                        u_entry[1] += 1
                    if rating is not None:
                        u_entry[2] += 1
                        u_entry[3] += rating
                        u_entry[4] += rating * rating
                    u_entry[5] = min(u_entry[5], age_days)
                    if is_pos and cat and cat != "Other":
                        u_entry[6][cat] += 1

        item_stats: dict[int, ItemHistoricalStats] = {}
        for iid, (cnt, pos_cnt, r_cnt, r_sum, pop_score, min_age) in item_acc.items():
            item_stats[iid] = ItemHistoricalStats(
                interaction_count=cnt,
                positive_count=pos_cnt,
                avg_rating=(r_sum / r_cnt) if r_cnt > 0 else float("nan"),
                popularity_score=float(pop_score),
                recency_days=float(min_age),
            )

        user_stats: dict[int, UserHistoricalStats] = {}
        for uid, (cnt, pos_cnt, r_cnt, r_sum, r_sq, min_age, cat_ctr) in user_acc.items():
            if r_cnt > 0:
                mean_r = r_sum / r_cnt
                var_r = max((r_sq / r_cnt) - (mean_r * mean_r), 0.0)
                std_r = math.sqrt(var_r) if r_cnt >= 2 else 0.0
            else:
                mean_r = float("nan")
                std_r = 0.0
            cat_dict = dict(cat_ctr)
            user_stats[uid] = UserHistoricalStats(
                history_len=cnt,
                positive_count=pos_cnt,
                positive_ratio=pos_cnt / cnt if cnt > 0 else 0.0,
                avg_rating=float(mean_r),
                rating_std=float(std_r),
                recency_days=float(min_age),
                category_counts=cat_dict,
                positive_total_cat_events=sum(cat_dict.values()),
                distinct_categories=len(cat_dict),
            )

        return cls(
            reference_time=reference_time,
            item_stats=item_stats,
            user_stats=user_stats,
            item_categories=cats,
            min_positive_rating=min_positive_rating,
            decay_rate=decay_rate,
        )

    def summarize_inline_history(
        self,
        history: Sequence[object] | None,
    ) -> UserHistoricalStats:
        """Compute exact user stats from an explicit runtime interaction sequence."""
        if not history:
            return UserHistoricalStats(
                history_len=0,
                positive_count=0,
                positive_ratio=0.0,
                avg_rating=float("nan"),
                rating_std=0.0,
                recency_days=float("nan"),
                category_counts={},
                positive_total_cat_events=0,
                distinct_categories=0,
            )

        cnt = 0
        pos_cnt = 0
        r_cnt = 0
        r_sum = 0.0
        r_sq = 0.0
        min_age = float("inf")
        cat_ctr: Counter[str] = Counter()

        timestamps = [
            row["event_ts"]
            for row in history
            if isinstance(row, Mapping) and isinstance(row.get("event_ts"), datetime)
        ]
        ref_ts = self.reference_time or (max(timestamps) if timestamps else None)

        for row in history:
            iid = extract_item_id(row)
            if iid is None:
                continue
            cnt += 1
            raw_rating = row.get("rating") if isinstance(row, Mapping) else None
            rating = float(raw_rating) if raw_rating is not None else None
            is_pos = rating is None or rating >= self.min_positive_rating
            if is_pos:
                pos_cnt += 1
            if rating is not None:
                r_cnt += 1
                r_sum += rating
                r_sq += rating * rating
            event_ts = row.get("event_ts") if isinstance(row, Mapping) else None
            if ref_ts is not None and isinstance(event_ts, datetime):
                age = max((ref_ts - event_ts).total_seconds() / 86_400.0, 0.0)
                min_age = min(min_age, age)
            cat = self.item_categories.get(iid, "Other")
            if is_pos and cat and cat != "Other":
                cat_ctr[cat] += 1

        if cnt == 0:
            return self.summarize_inline_history([])

        if r_cnt > 0:
            mean_r = r_sum / r_cnt
            var_r = max((r_sq / r_cnt) - (mean_r * mean_r), 0.0)
            std_r = math.sqrt(var_r) if r_cnt >= 2 else 0.0
        else:
            mean_r = float("nan")
            std_r = 0.0

        cat_dict = dict(cat_ctr)
        return UserHistoricalStats(
            history_len=cnt,
            positive_count=pos_cnt,
            positive_ratio=pos_cnt / cnt,
            avg_rating=float(mean_r),
            rating_std=float(std_r),
            recency_days=float(min_age) if math.isfinite(min_age) else float("nan"),
            category_counts=cat_dict,
            positive_total_cat_events=sum(cat_dict.values()),
            distinct_categories=len(cat_dict),
        )


class RankingFeatureExtractor:
    """Builds parity-guaranteed user-item feature matrices for Phase 6 LTR."""

    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __init__(
        self,
        *,
        stats_store: HistoricalStatisticsStore,
        item_metadata: Mapping[int, ItemStaticMeta] | None = None,
        content_recommender: Any | None = None,
        als_recommender: Any | None = None,
    ) -> None:
        self.stats_store = stats_store
        self.item_metadata = dict(item_metadata) if item_metadata is not None else {}
        self.content_recommender = content_recommender
        self.als_recommender = als_recommender

    def extract_for_user(
        self,
        user_id: int,
        candidates: Sequence[MergedCandidate],
        *,
        history: Sequence[object] | None = None,
    ) -> np.ndarray:
        """Extract aligned (len(candidates), N_FEATURES) float32 feature matrix."""
        n_cands = len(candidates)
        if n_cands == 0:
            return np.empty((0, N_FEATURES), dtype=np.float32)

        X = np.zeros((n_cands, N_FEATURES), dtype=np.float32)

        if history is not None:
            u_stats = self.stats_store.summarize_inline_history(history)
        else:
            u_stats = self.stats_store.user_stats.get(
                int(user_id),
                self.stats_store.summarize_inline_history(None),
            )

        # Broadcast Group B: User features
        X[:, FEATURE_INDEX["user_history_len"]] = float(u_stats.history_len)
        X[:, FEATURE_INDEX["user_positive_count"]] = float(u_stats.positive_count)
        X[:, FEATURE_INDEX["user_positive_ratio"]] = float(u_stats.positive_ratio)
        X[:, FEATURE_INDEX["user_avg_rating"]] = u_stats.avg_rating
        X[:, FEATURE_INDEX["user_rating_std"]] = u_stats.rating_std
        X[:, FEATURE_INDEX["user_recency_days"]] = u_stats.recency_days
        X[:, FEATURE_INDEX["user_category_diversity"]] = float(
            u_stats.distinct_categories
        )

        # Vectorized affinity prerequisites
        user_profile: np.ndarray | None = None
        if (
            self.content_recommender is not None
            and history is not None
            and len(self.content_recommender.item_ids) > 0
        ):
            sanitized_hist = [
                row for row in history if extract_item_id(row) is not None
            ]
            if sanitized_hist:
                user_profile = self.content_recommender._build_user_profile(
                    sanitized_hist
                )

        user_als_vec: np.ndarray | None = None
        als_data = (
            self.als_recommender.interaction_data
            if self.als_recommender is not None
            else None
        )
        if als_data is not None:
            u_idx = als_data.user_index(int(user_id))
            if (
                u_idx is not None
                and self.als_recommender._active_user_mask[u_idx]
                and np.any(self.als_recommender.user_factors[u_idx] != 0.0)
            ):
                user_als_vec = self.als_recommender.user_factors[u_idx]

        # Track embedding & ALS indices for vectorized candidate scoring
        cb_emb_indices: list[int] = []
        cb_cand_positions: list[int] = []
        als_item_indices: list[int] = []
        als_cand_positions: list[int] = []

        cb_index_map = (
            self.content_recommender._item_index
            if self.content_recommender is not None
            else {}
        )

        idx_in_pop = FEATURE_INDEX["in_popularity"]
        idx_in_cb = FEATURE_INDEX["in_content_based"]
        idx_in_iicf = FEATURE_INDEX["in_item_item_cf"]
        idx_in_als = FEATURE_INDEX["in_implicit_als"]
        idx_src_cnt = FEATURE_INDEX["source_count"]
        idx_is_fb = FEATURE_INDEX["is_fallback"]
        idx_pop_raw = FEATURE_INDEX["pop_raw_score"]
        idx_cb_raw = FEATURE_INDEX["cb_raw_score"]
        idx_iicf_raw = FEATURE_INDEX["iicf_raw_score"]
        idx_als_raw = FEATURE_INDEX["als_raw_score"]
        idx_pop_inv = FEATURE_INDEX["pop_inv_rank"]
        idx_cb_inv = FEATURE_INDEX["cb_inv_rank"]
        idx_iicf_inv = FEATURE_INDEX["iicf_inv_rank"]
        idx_als_inv = FEATURE_INDEX["als_inv_rank"]
        idx_fusion = FEATURE_INDEX["fusion_score"]
        idx_best_inv = FEATURE_INDEX["best_inv_rank"]
        idx_mean_inv = FEATURE_INDEX["mean_inv_rank"]

        idx_i_cnt = FEATURE_INDEX["item_train_interaction_count"]
        idx_i_pos = FEATURE_INDEX["item_train_positive_count"]
        idx_i_rat = FEATURE_INDEX["item_train_avg_rating"]
        idx_i_pop = FEATURE_INDEX["item_train_popularity_score"]
        idx_i_rec = FEATURE_INDEX["item_train_recency_days"]
        idx_i_pa = FEATURE_INDEX["item_price_available"]
        idx_i_lp = FEATURE_INDEX["item_log_price"]
        idx_i_mc = FEATURE_INDEX["item_metadata_completeness"]
        idx_i_emb = FEATURE_INDEX["item_has_embedding"]
        idx_i_cat = FEATURE_INDEX["item_category_id"]

        idx_ui_cat_m = FEATURE_INDEX["ui_category_match"]
        idx_ui_cat_s = FEATURE_INDEX["ui_category_affinity_share"]
        idx_ui_cb_pop = FEATURE_INDEX["ui_cb_x_pop"]
        idx_ui_multi = FEATURE_INDEX["ui_multi_source_agreement"]

        default_static = ItemStaticMeta(
            category="Unknown",
            category_id=CATEGORY_TO_ID["Unknown"],
            price_available=0.0,
            log_price=float("nan"),
            metadata_completeness=0.0,
        )

        for row_idx, cand in enumerate(candidates):
            iid = int(cand.item_id)
            src_scores = cand.source_scores
            src_ranks = cand.source_ranks
            src_count = len(cand.sources)

            # Group A: Candidate Source features
            inv_ranks: list[float] = []
            pop_inv = 0.0
            cb_inv = 0.0

            if "popularity" in src_ranks:
                X[row_idx, idx_in_pop] = 1.0
                X[row_idx, idx_pop_raw] = float(src_scores.get("popularity", 0.0))
                r = int(src_ranks["popularity"])
                pop_inv = (1.0 / r) if r > 0 else 0.0
                X[row_idx, idx_pop_inv] = pop_inv
                inv_ranks.append(pop_inv)
            if "content_based" in src_ranks:
                X[row_idx, idx_in_cb] = 1.0
                X[row_idx, idx_cb_raw] = float(src_scores.get("content_based", 0.0))
                r = int(src_ranks["content_based"])
                cb_inv = (1.0 / r) if r > 0 else 0.0
                X[row_idx, idx_cb_inv] = cb_inv
                inv_ranks.append(cb_inv)
            if "item_item_cf" in src_ranks:
                X[row_idx, idx_in_iicf] = 1.0
                X[row_idx, idx_iicf_raw] = float(src_scores.get("item_item_cf", 0.0))
                r = int(src_ranks["item_item_cf"])
                ir = (1.0 / r) if r > 0 else 0.0
                X[row_idx, idx_iicf_inv] = ir
                inv_ranks.append(ir)
            if "implicit_als" in src_ranks:
                X[row_idx, idx_in_als] = 1.0
                X[row_idx, idx_als_raw] = float(src_scores.get("implicit_als", 0.0))
                r = int(src_ranks["implicit_als"])
                ir = (1.0 / r) if r > 0 else 0.0
                X[row_idx, idx_als_inv] = ir
                inv_ranks.append(ir)

            X[row_idx, idx_src_cnt] = float(src_count)
            X[row_idx, idx_is_fb] = (
                1.0 if cand.metadata.get("is_fallback") is True else 0.0
            )
            X[row_idx, idx_fusion] = float(cand.score)
            if inv_ranks:
                X[row_idx, idx_best_inv] = max(inv_ranks)
                X[row_idx, idx_mean_inv] = sum(inv_ranks) / len(inv_ranks)

            # Group C: Item Historical + Safe Static Catalog Metadata
            i_hist = self.stats_store.item_stats.get(iid)
            if i_hist is not None:
                X[row_idx, idx_i_cnt] = float(i_hist.interaction_count)
                X[row_idx, idx_i_pos] = float(i_hist.positive_count)
                X[row_idx, idx_i_rat] = i_hist.avg_rating
                X[row_idx, idx_i_pop] = i_hist.popularity_score
                X[row_idx, idx_i_rec] = i_hist.recency_days
            else:
                X[row_idx, idx_i_rat] = float("nan")
                X[row_idx, idx_i_rec] = float("nan")

            static = self.item_metadata.get(iid, default_static)
            X[row_idx, idx_i_pa] = static.price_available
            X[row_idx, idx_i_lp] = static.log_price
            X[row_idx, idx_i_mc] = static.metadata_completeness
            emb_idx = cb_index_map.get(iid)
            X[row_idx, idx_i_emb] = 1.0 if emb_idx is not None else 0.0
            X[row_idx, idx_i_cat] = float(static.category_id)

            # Group D: User-Item Interaction Features
            cat = static.category
            if cat == "Unknown":
                cat = self.stats_store.item_categories.get(iid, "Unknown")
            if cat in u_stats.category_counts and u_stats.positive_total_cat_events > 0:
                X[row_idx, idx_ui_cat_m] = 1.0
                X[row_idx, idx_ui_cat_s] = (
                    u_stats.category_counts[cat] / u_stats.positive_total_cat_events
                )

            X[row_idx, idx_ui_cb_pop] = cb_inv * pop_inv
            X[row_idx, idx_ui_multi] = 1.0 if src_count >= 2 else 0.0

            if user_profile is not None and emb_idx is not None:
                cb_emb_indices.append(emb_idx)
                cb_cand_positions.append(row_idx)

            if user_als_vec is not None and als_data is not None:
                item_col = als_data.item_index(iid)
                if item_col is not None and self.als_recommender._active_item_mask[item_col]:
                    als_item_indices.append(item_col)
                    als_cand_positions.append(row_idx)

        # Vectorized dense affinities across candidates (even if source didn't return item!)
        if user_profile is not None and cb_emb_indices:
            sims = self.content_recommender.embeddings[cb_emb_indices] @ user_profile
            X[cb_cand_positions, FEATURE_INDEX["ui_content_profile_sim"]] = sims.astype(
                np.float32, copy=False
            )

        if user_als_vec is not None and als_item_indices:
            dots = self.als_recommender.item_factors[als_item_indices] @ user_als_vec
            X[als_cand_positions, FEATURE_INDEX["ui_als_dot_score"]] = dots.astype(
                np.float32, copy=False
            )

        return X
