from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.evaluation.evaluator import evaluate_recommender
from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender


def _build_synthetic_dataset(tmp_path: Path) -> tuple[list[dict[str, object]], Path]:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    interactions: list[dict[str, object]] = [
        # Training interactions
        {"user_id": 1, "item_id": 101, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 1, "item_id": 102, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 2, "item_id": 101, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 2, "item_id": 102, "event_type": "review", "rating": 4.0, "event_ts": ts, "split": "train"},
        {"user_id": 2, "item_id": 103, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 3, "item_id": 102, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 3, "item_id": 103, "event_type": "review", "rating": 4.0, "event_ts": ts, "split": "train"},
        {"user_id": 3, "item_id": 104, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 4, "item_id": 105, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},  # isolated item
        {"user_id": 5, "item_id": 106, "event_type": "review", "rating": 1.0, "event_ts": ts, "split": "train"},  # negative-only user
        {"user_id": 6, "item_id": 101, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},  # degree-1 positive user
        {"user_id": 7, "item_id": 101, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 7, "item_id": 102, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 7, "item_id": 103, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},
        {"user_id": 7, "item_id": 104, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "train"},  # saw all collaborative items
        # Validation interactions
        {"user_id": 1, "item_id": 103, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "validation"},
        {"user_id": 5, "item_id": 102, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "validation"},
        {"user_id": 6, "item_id": 102, "event_type": "review", "rating": 5.0, "event_ts": ts, "split": "validation"},
    ]

    embeddings_path = tmp_path / "embeddings.parquet"
    pl.DataFrame(
        {
            "item_id": [101, 102, 103, 104, 105, 106],
            "source_item_id": ["A", "B", "C", "D", "E", "F"],
            "embedding_0": [1.0, 0.9, 0.8, 0.0, 0.0, 0.0],
            "embedding_1": [0.0, 0.4, 0.6, 1.0, 0.0, 0.0],
            "embedding_2": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        }
    ).write_parquet(embeddings_path)

    return interactions, embeddings_path


def test_collaborative_recommenders_work_with_evaluator(tmp_path: Path) -> None:
    interactions, _ = _build_synthetic_dataset(tmp_path)
    train_rows = [r for r in interactions if r["split"] == "train"]
    train_matrix = build_interaction_matrix(train_rows, weighting="confidence_weighted")

    iicf = ItemItemCFRecommender(
        similarity_metric="shrinkage_cooccurrence",
        top_n_neighbors=10,
        min_cooccurrence=1,
        shrinkage=1.0,
    ).fit(train_matrix)

    als = ImplicitMFRecommender(
        factors=4,
        regularization=0.1,
        alpha=20.0,
        iterations=8,
        random_state=42,
    ).fit(train_matrix)

    pop = PopularityRecommender().fit(train_rows)
    als_fb = ImplicitMFRecommender(
        factors=4,
        regularization=0.1,
        alpha=20.0,
        iterations=8,
        random_state=42,
        fallback_recommender=pop,
    ).fit(train_matrix)

    for model in (iicf, als, als_fb):
        res = evaluate_recommender(
            interactions=interactions,
            recommender=lambda u, hist, k: [],
            k=3,
            evaluation_split="validation",
            batch_recommender=model.recommend_batch,
        )
        assert res.users_evaluated == 3
        assert 0.0 <= res.precision_at_k <= 1.0
        assert 0.0 <= res.recall_at_k <= 1.0
        assert 0.0 <= res.ndcg_at_k <= 1.0
        assert 0.0 <= res.hit_rate_at_k <= 1.0


def test_cold_start_and_edge_cases_with_hybrid_and_popularity_fallback(
    tmp_path: Path,
) -> None:
    interactions, embeddings_path = _build_synthetic_dataset(tmp_path)
    train_rows = [r for r in interactions if r["split"] == "train"]
    train_matrix = build_interaction_matrix(train_rows, weighting="confidence_weighted")

    pop = PopularityRecommender().fit(train_rows)
    cb = ContentBasedRecommender(embeddings_path=embeddings_path).fit()
    hybrid = HybridRecommender(content_recommender=cb, popularity_recommender=pop)

    iicf = ItemItemCFRecommender(min_cooccurrence=1, shrinkage=1.0).fit(train_matrix)
    als_standalone = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=8, random_state=42
    ).fit(train_matrix)
    als_hybrid_fb = ImplicitMFRecommender(
        factors=4,
        regularization=0.1,
        alpha=20.0,
        iterations=8,
        random_state=42,
        fallback_recommender=hybrid,
    ).fit(train_matrix)

    # 1. Zero-history new user & empty history
    assert iicf.recommend(user_id=9999, k=3, history=[]) == []
    assert als_standalone.recommend(user_id=9999, k=3, history=[]) == []
    fb_zero = als_hybrid_fb.recommend(user_id=9999, k=3, history=[])
    assert len(fb_zero) == 3
    assert len(set(fb_zero)) == 3

    # 2. Negative-only user (user 5)
    neg_hist = [{"item_id": 106, "rating": 1.0}]
    assert iicf.recommend(user_id=5, k=3, history=neg_hist) == []
    assert als_standalone.recommend(user_id=5, k=3, history=neg_hist) == []
    fb_neg = als_hybrid_fb.recommend(user_id=5, k=3, history=neg_hist)
    assert 106 not in fb_neg
    assert len(fb_neg) == 3

    # 3. Single positive interaction (user 6) & unknown item
    assert 101 not in iicf.recommend(user_id=6, k=3)
    assert 101 not in als_standalone.recommend(user_id=6, k=3)
    assert iicf.recommend(user_id=9999, k=3, history=[{"item_id": 888888, "rating": 5.0}]) == []

    # 4. Isolated item with no neighbors / inactive item (105 has 1 user, 106 has 0 positive users)
    assert iicf.similar_items(105, k=3) == []
    assert als_standalone.similar_items(106, k=3) == []

    # 5. User who has already seen all active items -> no unseen active candidates
    all_active_history = [101, 102, 103, 104, 105]
    assert als_standalone.recommend(user_id=7, k=5, history=all_active_history) == []
    assert iicf.recommend(user_id=7, k=5, history=all_active_history) == []

    # 6. Duplicate history items are excluded without duplicate outputs
    dup_hist = [101, 101, 102, 102]
    recs_dup = iicf.recommend(user_id=1, k=5, history=dup_hist)
    assert 101 not in recs_dup
    assert 102 not in recs_dup
    assert len(recs_dup) == len(set(recs_dup))

    # 7. Invalid k
    with pytest.raises(ValueError):
        als_standalone.recommend(1, k=0)
    with pytest.raises(ValueError):
        als_standalone.recommend(1, k=-2)

    # 8. Non-finite guard
    als_standalone.item_factors[0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        als_standalone.recommend(1, k=3)
