from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from src.candidate_generation.schemas import MergedCandidate
from src.ranking import (
    HistoricalStatisticsStore,
    RankingDataset,
    RankingDatasetConfig,
    RankingFeatureExtractor,
    build_ranking_dataset,
    build_relevance_label,
    label_user_target_items,
    sample_group_candidates,
)


def _cand(iid: int, score: float) -> MergedCandidate:
    return MergedCandidate(
        item_id=iid,
        score=score,
        sources=["popularity"],
        source_scores={"popularity": score * 100.0},
        source_ranks={"popularity": max(1, int(10 - score * 10))},
    )


def test_relevance_label_policies() -> None:
    assert build_relevance_label(5.0, policy="graded_rating") == 3
    assert build_relevance_label(4.0, policy="graded_rating") == 2
    assert build_relevance_label(3.0, policy="graded_rating") == 1
    assert build_relevance_label(2.0, policy="graded_rating") == 0
    assert build_relevance_label(2.0, policy="binary_positive") == 0
    assert build_relevance_label(4.0, policy="binary_positive") == 1
    assert build_relevance_label(1.0, policy="binary_interaction") == 1

    with pytest.raises(ValueError):
        build_relevance_label(5.0, policy="unknown")

    aggregated = label_user_target_items(
        [
            {"item_id": 10, "rating": 3.0},
            {"item_id": 10, "rating": 5.0},
            {"item_id": 11, "rating": 1.0},
        ],
        policy="graded_rating",
    )
    assert aggregated == {10: 3, 11: 0}


def test_negative_sampling_preserves_positives_and_group_order() -> None:
    cands = [_cand(i, 1.0 - i * 0.01) for i in range(1, 21)]
    # Deduplicate check with repeated item ID
    cands.append(_cand(5, 0.1))
    labels_map = {3: 3, 15: 2}

    sampled, labels = sample_group_candidates(
        cands,
        labels_map,
        max_negatives=6,
        hard_negative_fraction=0.5,
        rng=np.random.default_rng(7),
    )
    assert len(sampled) == 8  # 2 positives + 6 sampled negatives
    assert [c.item_id for c, lbl in zip(sampled, labels, strict=True) if lbl > 0] == [3, 15]
    assert len({c.item_id for c in sampled}) == 8


def test_build_and_persist_ranking_dataset(tmp_path: Path) -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    train_rows = [
        {"user_id": 1, "item_id": 100, "event_type": "review", "rating": 5.0, "event_ts": ts},
        {"user_id": 2, "item_id": 101, "event_type": "review", "rating": 5.0, "event_ts": ts},
    ]
    stats = HistoricalStatisticsStore.from_interactions(train_rows)
    extractor = RankingFeatureExtractor(stats_store=stats)

    pools = {
        1: [_cand(200, 0.9), _cand(201, 0.8), _cand(202, 0.7)],
        2: [_cand(203, 0.9), _cand(204, 0.8)],  # Zero positives in target -> dropped in train
        3: [],  # Empty group
    }
    target = {
        1: [{"item_id": 201, "rating": 5.0}],
        2: [{"item_id": 999, "rating": 5.0}],
    }
    cfg = RankingDatasetConfig(max_negatives_per_group=2, drop_zero_positive_groups_in_train=True)

    train_ds = build_ranking_dataset(
        candidates_by_user=pools,
        target_rows_by_user=target,
        feature_extractor=extractor,
        config=cfg,
        is_training=True,
    )
    assert train_ds.n_groups == 1
    assert train_ds.user_ids.tolist() == [1]
    assert train_ds.n_positives == 1
    assert train_ds.n_rows == 3  # 1 pos + 2 sampled negs

    save_dir = tmp_path / "ds"
    train_ds.save(save_dir)
    loaded = RankingDataset.load(save_dir)
    assert loaded.n_rows == train_ds.n_rows
    assert loaded.groups.tolist() == train_ds.groups.tolist()
    assert np.allclose(loaded.X, train_ds.X, equal_nan=True)
