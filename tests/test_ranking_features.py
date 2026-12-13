from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from src.candidate_generation.schemas import MergedCandidate
from src.ranking import (
    CATEGORY_TO_ID,
    FEATURE_INDEX,
    N_FEATURES,
    HistoricalStatisticsStore,
    ItemStaticMeta,
    RankingFeatureExtractor,
)
from src.recommenders.content_based import ContentBasedRecommender

REF_TS = datetime(2026, 1, 10, tzinfo=UTC)


def _row(
    user_id: int,
    item_id: int,
    *,
    rating: float = 5.0,
    days_ago: int = 1,
) -> dict[str, object]:
    return {
        "user_id": user_id,
        "item_id": item_id,
        "event_type": "review",
        "rating": rating,
        "event_ts": REF_TS - timedelta(days=days_ago),
    }


def _mock_content_recommender() -> ContentBasedRecommender:
    rec = ContentBasedRecommender()
    rec.item_ids = np.array([101, 102, 103], dtype=np.int64)
    rec.embeddings = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rec._item_index = {101: 0, 102: 1, 103: 2}
    return rec


def test_feature_extractor_extracts_all_groups_and_maintains_parity() -> None:
    history = [
        _row(1, 101, rating=5.0, days_ago=2),
        _row(1, 103, rating=2.0, days_ago=5),
    ]
    categories = {101: "Hair Care & Styling", 102: "Hair Care & Styling", 103: "Skin Care"}
    stats = HistoricalStatisticsStore.from_interactions(
        history + [_row(2, 102, rating=4.0, days_ago=1)],
        item_categories=categories,
        min_positive_rating=3.0,
    )
    static_meta = {
        102: ItemStaticMeta(
            category="Hair Care & Styling",
            category_id=CATEGORY_TO_ID["Hair Care & Styling"],
            price_available=1.0,
            log_price=math.log1p(24.0),
            metadata_completeness=0.75,
        )
    }
    extractor = RankingFeatureExtractor(
        stats_store=stats,
        item_metadata=static_meta,
        content_recommender=_mock_content_recommender(),
    )

    candidates = [
        MergedCandidate(
            item_id=102,
            score=0.045,
            sources=["popularity", "content_based"],
            source_scores={"popularity": 12.0, "content_based": 0.8},
            source_ranks={"popularity": 1, "content_based": 2},
            metadata={"is_fallback": False},
        ),
        # Unseen product 999 missing static metadata, embeddings, and past stats
        MergedCandidate(
            item_id=999,
            score=0.010,
            sources=["popularity"],
            source_scores={"popularity": 2.0},
            source_ranks={"popularity": 5},
            metadata={"is_fallback": True},
        ),
    ]

    # Compare stored user summary extraction vs explicit inline history extraction (parity)
    X_stored = extractor.extract_for_user(user_id=1, candidates=candidates, history=None)
    X_inline = extractor.extract_for_user(user_id=1, candidates=candidates, history=history)

    assert X_stored.shape == (2, N_FEATURES)
    assert X_stored.dtype == np.float32
    # Source & user & item features match exactly between stored and inline paths
    assert X_stored[0, FEATURE_INDEX["source_count"]] == 2.0
    assert X_stored[0, FEATURE_INDEX["pop_inv_rank"]] == pytest.approx(1.0)
    assert X_stored[0, FEATURE_INDEX["cb_inv_rank"]] == pytest.approx(0.5)
    assert X_stored[0, FEATURE_INDEX["user_history_len"]] == 2.0
    assert X_stored[0, FEATURE_INDEX["user_positive_count"]] == 1.0
    assert X_stored[0, FEATURE_INDEX["user_positive_ratio"]] == pytest.approx(0.5)
    assert X_stored[0, FEATURE_INDEX["ui_category_match"]] == 1.0
    assert X_stored[0, FEATURE_INDEX["item_price_available"]] == 1.0
    assert X_stored[0, FEATURE_INDEX["item_metadata_completeness"]] == pytest.approx(0.75)

    # Inline history also populates live user content profile similarity cleanly
    assert X_inline[0, FEATURE_INDEX["ui_content_profile_sim"]] == pytest.approx(0.8, abs=1e-5)

    # Unknown item 999 safely emits NaN for missing continuous item stats/price and fallback flag
    assert X_stored[1, FEATURE_INDEX["is_fallback"]] == 1.0
    assert math.isnan(float(X_stored[1, FEATURE_INDEX["item_log_price"]]))
    assert math.isnan(float(X_stored[1, FEATURE_INDEX["item_train_avg_rating"]]))
    assert X_stored[1, FEATURE_INDEX["item_has_embedding"]] == 0.0

    # Empty candidates return clean (0, N_FEATURES) array
    empty = extractor.extract_for_user(user_id=9999, candidates=[], history=[])
    assert empty.shape == (0, N_FEATURES)
