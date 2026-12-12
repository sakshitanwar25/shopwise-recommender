from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.item_item_cf import ItemItemCFRecommender


def _synthetic_interactions() -> pl.DataFrame:
    # Users 1, 2, 3 strongly co-interact with items 101 and 102.
    # Users 2, 3 also interact with 103.
    # User 4 interacts with 104 only (isolated item with no neighbors).
    # User 5 interacts with 101 (5.0) and 105 (1.0 negative).
    return pl.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 5],
            "item_id": [101, 102, 101, 102, 103, 101, 102, 103, 104, 101, 105],
            "event_type": ["review"] * 11,
            "rating": [5.0, 5.0, 5.0, 5.0, 4.0, 5.0, 4.0, 5.0, 5.0, 5.0, 1.0],
        }
    )


def test_cosine_jaccard_and_shrinkage_similar_items() -> None:
    df = _synthetic_interactions()

    cosine_rec = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=10,
        min_cooccurrence=1,
        shrinkage=0.0,
    ).fit(df)

    # Item 101 co-occurs with 102 (3 users) and 103 (2 users); 102 should rank first.
    sim_101 = cosine_rec.similar_items(101, k=5)
    assert sim_101[0] == 102
    assert 103 in sim_101
    assert 101 not in sim_101
    assert 104 not in sim_101
    assert len(sim_101) == len(set(sim_101))

    # Jaccard on binary matrix
    jaccard_rec = ItemItemCFRecommender(
        similarity_metric="jaccard",
        top_n_neighbors=10,
        min_cooccurrence=1,
        shrinkage=0.0,
    ).fit(df, weighting="positive_only")
    assert jaccard_rec.similar_items(101, k=2) == [102, 103]

    # Shrinkage co-occurrence
    shrink_rec = ItemItemCFRecommender(
        similarity_metric="shrinkage_cooccurrence",
        top_n_neighbors=10,
        min_cooccurrence=1,
        shrinkage=10.0,
    ).fit(df)
    assert shrink_rec.similar_items(101, k=2) == [102, 103]
    # 3 / (3 + 10) > 2 / (2 + 10)
    idx_101 = shrink_rec.interaction_data.item_index(101)  # type: ignore[union-attr]
    idx_102 = shrink_rec.interaction_data.item_index(102)  # type: ignore[union-attr]
    idx_103 = shrink_rec.interaction_data.item_index(103)  # type: ignore[union-attr]
    assert shrink_rec.similarity_matrix[idx_101, idx_102] > shrink_rec.similarity_matrix[idx_101, idx_103]


def test_top_n_pruning_and_min_cooccurrence() -> None:
    df = _synthetic_interactions()

    pruned_top1 = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=1,
        min_cooccurrence=1,
    ).fit(df)
    assert len(pruned_top1.similar_items(101, k=5)) == 1
    assert pruned_top1.similar_items(101, k=5) == [102]

    min_cooc_3 = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=10,
        min_cooccurrence=3,
    ).fit(df)
    # Only (101, 102) has 3 overlapping positive users.
    assert min_cooc_3.similar_items(101, k=5) == [102]
    assert min_cooc_3.similar_items(103, k=5) == []


def test_personalized_recommend_and_seen_exclusion() -> None:
    df = _synthetic_interactions()
    rec = ItemItemCFRecommender(similarity_metric="cosine", top_n_neighbors=10).fit(df)

    # User 1 has seen 101 and 102 -> should receive 103 (only unseen neighbor)
    recs_user1 = rec.recommend(user_id=1, k=5)
    assert recs_user1 == [103]
    assert 101 not in recs_user1
    assert 102 not in recs_user1

    # Explicit history with duplicates & integer list
    recs_explicit = rec.recommend(
        user_id=999,
        k=5,
        history=[101, 101],
    )
    assert recs_explicit == [102, 103]

    # Explicit mapping history with negative rating ignored, seen still excluded
    recs_mapping = rec.recommend(
        user_id=999,
        k=5,
        history=[
            {"item_id": 101, "rating": 5.0},
            {"item_id": 102, "rating": 1.0},
        ],
    )
    assert 101 not in recs_mapping
    assert 102 not in recs_mapping
    assert recs_mapping == [103]


def test_batch_and_single_user_parity_and_edge_cases() -> None:
    df = _synthetic_interactions()
    rec = ItemItemCFRecommender(similarity_metric="cosine", top_n_neighbors=10).fit(df)

    histories = {
        1: [{"item_id": 101, "rating": 5.0}, {"item_id": 102, "rating": 5.0}],
        4: [{"item_id": 104, "rating": 5.0}],  # isolated item -> no neighbors
        50: [],  # empty history
        51: [{"item_id": 999999, "rating": 5.0}],  # unknown item
        52: [{"item_id": 101, "rating": 5.0}],
    }

    batch_recs = rec.recommend_batch(user_histories=histories, k=5)
    assert list(batch_recs.keys()) == [1, 4, 50, 51, 52]
    assert batch_recs[1] == [103]
    assert batch_recs[4] == []
    assert batch_recs[50] == []
    assert batch_recs[51] == []
    assert batch_recs[52] == [102, 103]

    for uid, hist in histories.items():
        assert rec.recommend(user_id=uid, k=5, history=hist) == batch_recs[uid]

    # Unknown user without history & unknown item in similar_items
    assert rec.recommend(user_id=888888, k=5) == []
    assert rec.similar_items(999999, k=5) == []
    assert rec.similar_items(104, k=5) == []


def test_invalid_inputs_and_non_finite_guard() -> None:
    df = _synthetic_interactions()

    with pytest.raises(ValueError, match="shrinkage must be greater than 0"):
        ItemItemCFRecommender(similarity_metric="shrinkage_cooccurrence", shrinkage=0.0)

    rec = ItemItemCFRecommender().fit(df)

    with pytest.raises(ValueError, match="k must be greater than 0"):
        rec.recommend(user_id=1, k=0)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        rec.recommend(user_id=1, k=-3)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        rec.similar_items(101, k=0)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        rec.recommend_batch({1: []}, k=0)

    # Inject non-finite similarity into sparse matrix and verify it is ignored
    idx_101 = rec.interaction_data.item_index(101)  # type: ignore[union-attr]
    idx_102 = rec.interaction_data.item_index(102)  # type: ignore[union-attr]
    rec.similarity_matrix[idx_101, idx_102] = np.nan

    sim = rec.similar_items(101, k=5)
    assert 102 not in sim
    assert sim == [103]

    recs = rec.recommend(user_id=999, k=5, history=[101])
    assert 102 not in recs
    assert recs == [103]


def test_deterministic_reproducibility_and_serialization(tmp_path: Path) -> None:
    df = _synthetic_interactions()
    data = build_interaction_matrix(df, weighting="confidence_weighted")

    rec_a = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=5,
        shrinkage=5.0,
        normalize_scores=True,
    ).fit(data)
    rec_b = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=5,
        shrinkage=5.0,
        normalize_scores=True,
    ).fit(data)

    assert (rec_a.similarity_matrix != rec_b.similarity_matrix).nnz == 0
    assert rec_a.similar_items(101, k=5) == rec_b.similar_items(101, k=5)
    assert rec_a.recommend(1, k=5) == rec_b.recommend(1, k=5)

    model_dir = tmp_path / "item_item_cf"
    rec_a.save(model_dir)
    loaded = ItemItemCFRecommender.load(model_dir)

    assert loaded.similar_items(101, k=5) == rec_a.similar_items(101, k=5)
    assert loaded.recommend(1, k=5) == rec_a.recommend(1, k=5)
    assert loaded.recommend_batch({5: [{"item_id": 101, "rating": 5.0}]}, k=5) == (
        rec_a.recommend_batch({5: [{"item_id": 101, "rating": 5.0}]}, k=5)
    )
