from __future__ import annotations

import math

import pytest

from src.candidate_generation import SourceCandidate, merge_candidates


def _sample_sources() -> dict[str, list[SourceCandidate]]:
    return {
        "popularity": [
            SourceCandidate(item_id=10, score=500.0, rank=1, source="popularity"),
            SourceCandidate(item_id=20, score=300.0, rank=2, source="popularity"),
            SourceCandidate(item_id=30, score=100.0, rank=3, source="popularity"),
        ],
        "content_based": [
            SourceCandidate(item_id=20, score=0.95, rank=1, source="content_based"),
            SourceCandidate(item_id=40, score=0.80, rank=2, source="content_based"),
            SourceCandidate(item_id=10, score=0.60, rank=3, source="content_based"),
        ],
        "implicit_als": [
            SourceCandidate(item_id=20, score=1.2, rank=1, source="implicit_als"),
            SourceCandidate(item_id=50, score=0.4, rank=2, source="implicit_als"),
        ],
    }


def test_merge_preserves_full_source_attribution_and_raw_scores() -> None:
    merged = merge_candidates(
        _sample_sources(),
        max_candidates=10,
        fusion_strategy="rrf",
        rrf_k=60,
        item_metadata={20: {"inferred_category": "Hair"}},
    )
    by_id = {c.item_id: c for c in merged}

    # Item 20 was retrieved by all three sources -> preserves all three raw scores & ranks.
    cand_20 = by_id[20]
    assert merged[0].item_id == 20
    assert cand_20.sources == ["popularity", "content_based", "implicit_als"]
    assert cand_20.source_scores == {
        "popularity": 300.0,
        "content_based": 0.95,
        "implicit_als": 1.2,
    }
    assert cand_20.source_ranks == {
        "popularity": 2,
        "content_based": 1,
        "implicit_als": 1,
    }
    assert cand_20.metadata["source_count"] == 3
    assert cand_20.metadata["inferred_category"] == "Hair"
    assert len(merged) == 5  # Deduplicated to {10, 20, 30, 40, 50}


def test_merge_supports_all_fusion_strategies_and_weights() -> None:
    sources = _sample_sources()
    for strategy in ("rrf", "minmax_weighted", "rank_weighted", "union"):
        merged = merge_candidates(
            sources,
            max_candidates=3,
            fusion_strategy=strategy,
            source_weights={"popularity": 0.5, "content_based": 1.5, "implicit_als": 1.0},
        )
        assert len(merged) == 3
        assert len({c.item_id for c in merged}) == 3
        scores = [c.score for c in merged]
        assert scores == sorted(scores, reverse=True)


def test_merge_filters_seen_unavailable_nonfinite_and_respects_limit() -> None:
    sources = {
        "content_based": [
            SourceCandidate(item_id=10, score=0.9, rank=1, source="content_based"),
            SourceCandidate(item_id=11, score=math.nan, rank=2, source="content_based"),
            SourceCandidate(item_id=12, score=0.7, rank=3, source="content_based"),
            SourceCandidate(item_id=13, score=0.6, rank=4, source="content_based"),
            # Duplicate inside same source
            SourceCandidate(item_id=12, score=0.1, rank=5, source="content_based"),
        ]
    }
    merged = merge_candidates(
        sources,
        max_candidates=2,
        seen_items={10},
        exclude_seen=True,
        allowed_items={10, 12, 13},
    )
    assert [c.item_id for c in merged] == [12, 13]
    assert merged[0].source_scores["content_based"] == 0.7


def test_merge_is_deterministic_and_validates_args() -> None:
    sources = _sample_sources()
    first = merge_candidates(sources, fusion_strategy="rrf", max_candidates=5)
    second = merge_candidates(sources, fusion_strategy="rrf", max_candidates=5)
    assert [(c.item_id, c.score, c.sources) for c in first] == [
        (c.item_id, c.score, c.sources) for c in second
    ]

    with pytest.raises(ValueError):
        merge_candidates(sources, max_candidates=0)
    with pytest.raises(ValueError):
        merge_candidates(sources, fusion_strategy="invalid")
    with pytest.raises(ValueError):
        merge_candidates(sources, rrf_k=0)
    with pytest.raises(ValueError):
        merge_candidates(sources, source_weights={"popularity": -1.0})
