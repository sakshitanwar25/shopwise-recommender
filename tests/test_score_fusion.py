from __future__ import annotations

import math

import pytest

from src.candidate_generation.score_fusion import (
    normalize_minmax,
    normalize_rank,
    rrf_score,
)


def test_normalize_minmax_handles_standard_constant_and_non_finite() -> None:
    assert normalize_minmax([]) == []
    assert normalize_minmax([10.0, 20.0, 30.0]) == pytest.approx([0.0, 0.5, 1.0])
    # Single or constant finite values receive 1.0 rather than collapsing to 0.0.
    assert normalize_minmax([5.0]) == [1.0]
    assert normalize_minmax([3.0, 3.0]) == [1.0, 1.0]
    # Non-finite values map to 0.0 without corrupting min/max bounds.
    assert normalize_minmax([2.0, math.nan, 6.0, math.inf]) == pytest.approx(
        [0.0, 0.0, 1.0, 0.0]
    )
    assert normalize_minmax([math.nan, -math.inf]) == [0.0, 0.0]


def test_normalize_rank_is_monotone_in_unit_interval() -> None:
    assert normalize_rank([]) == []
    assert normalize_rank([1, 2, 3, 4], list_size=4) == pytest.approx(
        [1.0, 0.75, 0.5, 0.25]
    )
    assert normalize_rank([0, -1, 10], list_size=4) == pytest.approx([0.0, 0.0, 0.25])


def test_rrf_score_formula() -> None:
    assert rrf_score(1, rrf_k=60) == pytest.approx(1.0 / 61.0)
    assert rrf_score(10, rrf_k=60) == pytest.approx(1.0 / 70.0)
    assert rrf_score(1, rrf_k=60) > rrf_score(2, rrf_k=60)
    assert rrf_score(0, rrf_k=60) == 0.0
    assert rrf_score(1, rrf_k=0) == 0.0
