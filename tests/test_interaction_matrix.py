from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from src.features.interaction_matrix import (
    InteractionMatrixData,
    build_interaction_matrix,
    compute_interaction_weight,
)


def _sample_interactions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [30, 10, 10, 20, 10, 40],
            "item_id": [300, 100, 100, 200, 200, 100],
            "event_type": [
                "review",
                "review",
                "review",
                "review",
                "review",
                "review",
            ],
            "rating": [5.0, 4.0, 5.0, 2.0, 3.0, 1.0],
        }
    )


def test_compute_interaction_weight_strategies() -> None:
    assert compute_interaction_weight(1.0, weighting="binary") == 1.0
    assert compute_interaction_weight(5.0, weighting="binary") == 1.0

    assert compute_interaction_weight(2.0, weighting="positive_only") == 0.0
    assert compute_interaction_weight(3.0, weighting="positive_only") == 1.0
    assert compute_interaction_weight(5.0, weighting="positive_only") == 1.0

    assert compute_interaction_weight(1.0, weighting="confidence_weighted") == 0.0
    assert compute_interaction_weight(2.9, weighting="confidence_weighted") == 0.0
    assert compute_interaction_weight(3.0, weighting="confidence_weighted") == 0.5
    assert compute_interaction_weight(4.0, weighting="confidence_weighted") == 2.0
    assert compute_interaction_weight(5.0, weighting="confidence_weighted") == 2.0
    assert (
        compute_interaction_weight(
            None, event_type="purchase", weighting="confidence_weighted"
        )
        == 2.0
    )


def test_build_interaction_matrix_binary_and_mappings() -> None:
    df = _sample_interactions()
    data = build_interaction_matrix(df, weighting="binary")

    assert isinstance(data.matrix, sp.csr_matrix)
    assert data.matrix.dtype == np.float32
    assert data.n_users == 4
    assert data.n_items == 3
    assert data.source_rows == 6
    assert data.duplicate_pairs_collapsed == 1

    # Deterministic sorted IDs
    assert data.user_ids.tolist() == [10, 20, 30, 40]
    assert data.item_ids.tolist() == [100, 200, 300]

    # Binary caps duplicate (10, 100) at 1.0 and keeps negative ratings as 1.0
    assert data.nnz == 5
    assert data.active_users == 4
    assert data.active_items == 3
    assert data.matrix[data.user_index(10), data.item_index(100)] == pytest.approx(1.0)
    assert data.matrix[data.user_index(20), data.item_index(200)] == pytest.approx(1.0)
    assert data.matrix[data.user_index(40), data.item_index(100)] == pytest.approx(1.0)
    assert data.user_seen_items(10) == {100, 200}
    assert data.user_seen_items(999) == set()


def test_build_interaction_matrix_positive_only_drops_negative_ratings() -> None:
    df = _sample_interactions()
    data = build_interaction_matrix(df, weighting="positive_only")

    # Users 20 (rating 2.0) and 40 (rating 1.0) have zero positive entries.
    assert data.n_users == 4
    assert data.n_items == 3
    assert data.active_users == 2
    assert data.active_items == 3
    assert data.nnz == 3
    assert data.matrix[data.user_index(10), data.item_index(100)] == pytest.approx(1.0)
    assert data.matrix[data.user_index(10), data.item_index(200)] == pytest.approx(1.0)
    assert data.matrix[data.user_index(20), data.item_index(200)] == pytest.approx(0.0)
    assert data.user_seen_items(20) == set()


def test_build_interaction_matrix_confidence_weighted_sums_duplicates() -> None:
    df = _sample_interactions()
    data = build_interaction_matrix(df, weighting="confidence_weighted")

    # (10, 100) appears twice with ratings 4.0 (2.0) and 5.0 (2.0) -> 4.0
    # (10, 200) has rating 3.0 -> 0.5
    # (30, 300) has rating 5.0 -> 2.0
    # (20, 200) and (40, 100) have < 3.0 -> 0.0 (eliminated)
    assert data.nnz == 3
    assert data.matrix[data.user_index(10), data.item_index(100)] == pytest.approx(4.0)
    assert data.matrix[data.user_index(10), data.item_index(200)] == pytest.approx(0.5)
    assert data.matrix[data.user_index(30), data.item_index(300)] == pytest.approx(2.0)


def test_build_interaction_matrix_drop_inactive() -> None:
    df = _sample_interactions()
    data = build_interaction_matrix(
        df,
        weighting="positive_only",
        drop_inactive=True,
    )
    assert data.user_ids.tolist() == [10, 30]
    assert data.item_ids.tolist() == [100, 200, 300]
    assert data.n_users == 2
    assert data.active_users == 2


def test_build_interaction_matrix_rejects_non_train_splits() -> None:
    df = pl.DataFrame(
        {
            "user_id": [1, 2],
            "item_id": [10, 20],
            "rating": [5.0, 5.0],
            "split": ["train", "validation"],
        }
    )

    with pytest.raises(ValueError, match="non-train rows"):
        build_interaction_matrix(df)


def test_build_interaction_matrix_accepts_mapping_sequence() -> None:
    rows = [
        {"user_id": 2, "item_id": 100, "rating": 5.0},
        {"user_id": 1, "item_id": 200, "rating": 4.0},
    ]
    data = build_interaction_matrix(rows, weighting="confidence_weighted")
    assert data.user_ids.tolist() == [1, 2]
    assert data.item_ids.tolist() == [100, 200]
    assert data.nnz == 2


def test_save_and_load_interaction_matrix_roundtrip(tmp_path: Path) -> None:
    df = _sample_interactions()
    original = build_interaction_matrix(df, weighting="confidence_weighted")

    artifact_dir = tmp_path / "interaction_matrix"
    original.save(artifact_dir)

    loaded = InteractionMatrixData.load(artifact_dir)
    assert loaded.weighting == original.weighting
    assert loaded.n_users == original.n_users
    assert loaded.n_items == original.n_items
    assert loaded.nnz == original.nnz
    assert loaded.source_rows == original.source_rows
    assert loaded.duplicate_pairs_collapsed == original.duplicate_pairs_collapsed
    assert np.array_equal(loaded.user_ids, original.user_ids)
    assert np.array_equal(loaded.item_ids, original.item_ids)
    assert (loaded.matrix != original.matrix).nnz == 0
