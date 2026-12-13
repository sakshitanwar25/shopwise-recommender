from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from src.candidate_generation import (
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
)
from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

REF_TS = datetime(2026, 1, 1, tzinfo=UTC)


def _row(
    user_id: int,
    item_id: int,
    *,
    rating: float = 5.0,
    days_ago: int = 0,
    event_type: str = "review",
) -> dict[str, object]:
    return {
        "user_id": user_id,
        "item_id": item_id,
        "event_type": event_type,
        "rating": rating,
        "event_ts": REF_TS - timedelta(days=days_ago),
    }


def _write_synthetic_embeddings(path: Path) -> Path:
    df = pl.DataFrame(
        {
            "item_id": [101, 102, 103, 104, 105],
            "embedding_0": [1.0, 0.9, 0.1, 0.0, 0.2],
            "embedding_1": [0.0, 0.4358899, 0.9949874, 1.0, 0.9797959],
        }
    )
    df.write_parquet(path)
    return path


def _synthetic_interactions() -> list[dict[str, object]]:
    return [
        _row(1, 101, rating=5.0, days_ago=1),
        _row(1, 102, rating=5.0, days_ago=1),
        _row(2, 101, rating=5.0, days_ago=2),
        _row(2, 102, rating=4.0, days_ago=2),
        _row(2, 103, rating=5.0, days_ago=1),
        _row(3, 102, rating=5.0, days_ago=3),
        _row(3, 104, rating=5.0, days_ago=1),
        _row(4, 103, rating=4.0, days_ago=1),
        _row(4, 105, rating=5.0, days_ago=0),
        # Negative-only user (below threshold 3.0)
        _row(5, 105, rating=1.0, days_ago=1),
    ]


def test_popularity_candidate_generator_scores_category_and_filters() -> None:
    interactions = _synthetic_interactions()
    categories = {101: "Hair", 102: "Hair", 103: "Skin", 104: "Skin", 105: "Tools"}
    pop = PopularityRecommender().fit(interactions, item_categories=categories)

    gen = PopularityCandidateGenerator(
        pop,
        item_categories=categories,
        infer_category_from_history=True,
    )
    cands = gen.generate(
        user_id=1,
        k=3,
        history=[{"item_id": 102}],
        exclude_seen=True,
    )
    assert len(cands) == 3
    assert all(c.source == "popularity" for c in cands)
    assert all(c.item_id != 102 for c in cands)
    # History item 102 is "Hair", so unseen Hair item 101 must rank first.
    assert cands[0].item_id == 101
    assert cands[0].rank == 1
    assert cands[0].score > 0.0

    # Allowed-items filter restricts unavailable items cleanly.
    restricted = gen.generate(
        user_id=9999,
        k=5,
        history=[],
        allowed_items={103, 105},
    )
    assert {c.item_id for c in restricted} == {103, 105}


def test_content_candidate_generator_validates_and_handles_edge_cases(
    tmp_path: Path,
) -> None:
    emb_path = _write_synthetic_embeddings(tmp_path / "emb.parquet")

    with pytest.raises(FileNotFoundError):
        ContentBasedCandidateGenerator.from_embeddings(tmp_path / "missing.parquet")

    unfitted = ContentBasedRecommender(embeddings_path=emb_path)
    with pytest.raises(RuntimeError):
        ContentBasedCandidateGenerator(unfitted).generate(user_id=1, k=3)

    gen = ContentBasedCandidateGenerator.from_embeddings(emb_path, batch_size=2)

    # Normal positive history -> 102 should be top match for 101.
    hist = [_row(1, 101, rating=5.0)]
    cands = gen.generate(user_id=1, k=3, history=hist)
    assert [c.item_id for c in cands] == [102, 105, 103]
    assert cands[0].score == pytest.approx(0.9, abs=1e-5)

    # Negative-only history or unknown item -> empty personalized list (no bogus catalog tail).
    assert gen.generate(user_id=5, k=3, history=[_row(5, 101, rating=1.0)]) == []
    assert gen.generate(user_id=8, k=3, history=[_row(8, 99999, rating=5.0)]) == []

    # Malformed rows are sanitized safely without crashing.
    malformed = [None, {"bad": 1}, {"item_id": "nope"}, _row(1, 101, rating=5.0)]
    batch = gen.generate_batch({1: malformed, 9: []}, k=2)
    assert [c.item_id for c in batch[1]] == [102, 105]
    assert batch[9] == []


def test_item_item_cf_candidate_generator_and_artifact_reload(tmp_path: Path) -> None:
    interactions = _synthetic_interactions()
    matrix_data = build_interaction_matrix(
        interactions,
        weighting="confidence_weighted",
        min_positive_rating=3.0,
    )
    cf = ItemItemCFRecommender(
        similarity_metric="cosine",
        top_n_neighbors=10,
        min_cooccurrence=1,
        shrinkage=0.0,
    ).fit(matrix_data)
    model_dir = tmp_path / "iicf"
    cf.save(model_dir)

    gen = ItemItemCFCandidateGenerator.from_artifact(model_dir)

    # User 1 has seen 101 and 102; 103 & 104 are neighbors.
    explicit_cands = gen.generate(
        user_id=1,
        k=3,
        history=[_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)],
    )
    assert explicit_cands
    assert {c.item_id for c in explicit_cands}.issubset({103, 104})

    # Unknown history or negative-only -> []
    assert gen.generate(user_id=999, k=3, history=[]) == []
    assert gen.generate(user_id=5, k=3, history=[_row(5, 105, rating=1.0)]) == []

    batch = gen.generate_batch(
        {
            1: [_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)],
            999: [],
        },
        k=3,
    )
    assert [c.item_id for c in batch[1]] == [c.item_id for c in explicit_cands]
    assert batch[999] == []


def test_implicit_als_candidate_generator_excludes_cold_fallback(tmp_path: Path) -> None:
    interactions = _synthetic_interactions()
    matrix_data = build_interaction_matrix(
        interactions,
        weighting="confidence_weighted",
        min_positive_rating=3.0,
    )
    als = ImplicitMFRecommender(
        factors=4,
        regularization=0.1,
        alpha=20.0,
        iterations=6,
        random_state=42,
    ).fit(matrix_data)
    model_dir = tmp_path / "als"
    als.save(model_dir)

    gen = ImplicitALSCandidateGenerator.from_artifact(model_dir)

    # Active training user gets scored latent candidates excluding seen items.
    user1_cands = gen.generate(
        user_id=1,
        k=3,
        history=[_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)],
    )
    assert user1_cands
    assert all(c.item_id not in {101, 102} for c in user1_cands)

    # Inactive negative-only user (deg=0) and unknown user must yield [] (no silent fallback).
    assert gen.generate(user_id=5, k=3, history=[_row(5, 105, rating=1.0)]) == []
    assert gen.generate(user_id=9999, k=3, history=[]) == []

    batch = gen.generate_batch(
        {1: [_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)], 5: [], 9999: []},
        k=3,
    )
    assert [c.item_id for c in batch[1]] == [c.item_id for c in user1_cands]
    assert batch[5] == []
    assert batch[9999] == []


def test_generator_input_validation() -> None:
    pop = PopularityRecommender().fit([_row(1, 101)])
    gen = PopularityCandidateGenerator(pop)

    with pytest.raises(ValueError):
        gen.generate(user_id=1, k=0)
    with pytest.raises(ValueError):
        gen.generate(user_id=1, k=-5)
    with pytest.raises(ValueError):
        gen.generate(user_id=True, k=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gen.generate(user_id=None, k=2)  # type: ignore[arg-type]
