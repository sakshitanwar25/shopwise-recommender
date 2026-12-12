
from __future__ import annotations

from collections.abc import Mapping

import pytest

from src.recommenders.hybrid import HybridRecommender


class FakeContentRecommender:
    """Mock content recommender for isolated unit tests."""

    def __init__(
        self,
        results: dict[int, list[int]],
    ) -> None:
        self.results = results
        self.called = False

    def recommend_batch(
        self,
        user_histories: Mapping[
            int,
            list[Mapping[str, object]],
        ],
        k: int = 10,
        batch_size: int = 64,
    ) -> dict[int, list[int]]:
        self.called = True
        return {
            user_id: recommendations[:k]
            for user_id, recommendations in self.results.items()
            if user_id in user_histories
        }


class FakePopularityRecommender:
    """Mock popularity recommender for isolated unit tests."""

    def __init__(
        self,
        results: list[int],
        category_results: dict[str, list[int]] | None = None,
    ) -> None:
        self.results = results
        self.category_results = category_results or {}
        self.called = False
        self.last_requested_k: int | None = None
        self.last_history: set[int] = set()
        self.last_context: Mapping[str, object] | None = None

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, object] | None = None,
        history: list[int] | set[int] | None = None,
    ) -> list[int]:
        del user_id
        self.called = True
        self.last_requested_k = k
        self.last_context = context
        self.last_history = set(history or [])

        ranked = self.results
        if context and context.get("category"):
            category = str(context["category"])
            if category in self.category_results:
                ranked = self.category_results[category] + [
                    item
                    for item in self.results
                    if item not in self.category_results[category]
                ]

        return [
            item_id
            for item_id in ranked
            if item_id not in self.last_history
        ][:k]


def make_hybrid(
    content_results: dict[int, list[int]],
    popularity_results: list[int],
) -> tuple[HybridRecommender, FakeContentRecommender, FakePopularityRecommender]:
    content = FakeContentRecommender(content_results)
    popularity = FakePopularityRecommender(popularity_results)

    hybrid = HybridRecommender(
        content_recommender=content,  # type: ignore[arg-type]
        popularity_recommender=popularity,  # type: ignore[arg-type]
    )

    return hybrid, content, popularity


def make_history(*item_ids: int) -> list[dict[str, object]]:
    return [{"item_id": item_id} for item_id in item_ids]


def test_content_only_recommendations() -> None:
    hybrid, content, popularity = make_hybrid(
        content_results={1: [10, 20, 30]},
        popularity_results=[40, 50],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=3,
    )

    assert results[1] == [10, 20, 30]
    assert content.called
    assert not popularity.called


def test_popularity_only_fallback() -> None:
    hybrid, content, popularity = make_hybrid(
        content_results={},
        popularity_results=[10, 20, 30],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=3,
    )

    assert results[1] == [10, 20, 30]
    assert content.called
    assert popularity.called
    assert popularity.last_requested_k == 3


def test_combines_content_and_popularity() -> None:
    hybrid, _, popularity = make_hybrid(
        content_results={1: [10, 20]},
        popularity_results=[20, 30, 40, 50],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=4,
    )

    assert results[1] == [10, 20, 30, 40]
    assert popularity.called
    assert popularity.last_requested_k == 2


def test_seen_items_are_excluded() -> None:
    hybrid, _, _ = make_hybrid(
        content_results={1: [10, 99, 20]},
        popularity_results=[99, 30, 40],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=4,
    )

    assert results[1] == [10, 20, 30, 40]
    assert 99 not in results[1]


def test_duplicate_recommendations_are_excluded() -> None:
    hybrid, _, _ = make_hybrid(
        content_results={1: [10, 10, 20]},
        popularity_results=[20, 30, 30, 40],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=5,
    )

    assert results[1] == [10, 20, 30, 40]
    assert len(results[1]) == len(set(results[1]))


def test_popularity_is_not_called_when_content_fills_k() -> None:
    hybrid, _, popularity = make_hybrid(
        content_results={1: [10, 20, 30]},
        popularity_results=[40, 50],
    )

    results = hybrid.recommend_batch(
        user_histories={1: make_history(99)},
        k=3,
    )

    assert results[1] == [10, 20, 30]
    assert not popularity.called


def test_invalid_k_raises_value_error() -> None:
    hybrid, _, _ = make_hybrid({}, [])

    with pytest.raises(ValueError, match="k must be greater than 0"):
        hybrid.recommend_batch(
            user_histories={1: make_history(99)},
            k=0,
        )


def test_invalid_batch_size_raises_value_error() -> None:
    content = FakeContentRecommender({})
    popularity = FakePopularityRecommender([])

    with pytest.raises(
        ValueError,
        match="batch_size must be greater than 0",
    ):
        HybridRecommender(
            content_recommender=content,  # type: ignore[arg-type]
            popularity_recommender=popularity,  # type: ignore[arg-type]
            batch_size=0,
        )

def test_true_cold_start_user_receives_popularity_recommendations() -> None:
    """A user with no interaction history receives fallback recommendations."""

    hybrid, content, popularity = make_hybrid(
        content_results={},
        popularity_results=[101, 102, 103, 104, 105],
    )

    results = hybrid.recommend_batch(
        user_histories={999: []},
        k=5,
    )

    assert results[999] == [101, 102, 103, 104, 105]
    assert content.called
    assert popularity.called
    assert popularity.last_history == set()


def test_cold_start_user_is_supported_in_mixed_batch() -> None:
    """Cold-start and existing users can be processed together."""

    hybrid, _, popularity = make_hybrid(
        content_results={1: [10, 20]},
        popularity_results=[30, 40, 50, 60],
    )

    results = hybrid.recommend_batch(
        user_histories={
            1: make_history(99),
            999: [],
        },
        k=3,
    )

    assert results[1] == [10, 20, 30]
    assert results[999] == [30, 40, 50]
    assert popularity.called


def test_single_user_recommend_matches_batch() -> None:
    hybrid, _, _ = make_hybrid(
        content_results={1: [10, 20], 2: []},
        popularity_results=[20, 30, 40, 50],
    )

    histories = {
        1: make_history(99),
        2: make_history(30),
        999: [],
    }

    batch_results = hybrid.recommend_batch(user_histories=histories, k=3)

    for user_id, history in histories.items():
        single_result = hybrid.recommend(
            user_id=user_id,
            k=3,
            history=history,
        )
        assert single_result == batch_results[user_id]


def test_single_user_recommend_invalid_k_raises_value_error() -> None:
    hybrid, _, _ = make_hybrid({}, [])

    with pytest.raises(ValueError, match="k must be greater than 0"):
        hybrid.recommend(user_id=1, k=0, history=[])


def test_hybrid_category_context_and_unknown_or_empty_fallback() -> None:
    content = FakeContentRecommender({})
    popularity = FakePopularityRecommender(
        results=[10, 20, 30],
        category_results={"Skin Care": [200, 201, 202]},
    )
    hybrid = HybridRecommender(
        content_recommender=content,  # type: ignore[arg-type]
        popularity_recommender=popularity,  # type: ignore[arg-type]
    )

    # Known category context for cold-start user
    skincare_recs = hybrid.recommend(
        user_id=10,
        k=3,
        context={"category": "Skin Care"},
        history=[],
    )
    assert skincare_recs == [200, 201, 202]
    assert popularity.last_context == {"category": "Skin Care"}

    # Unknown category falls back to global popularity
    unknown_recs = hybrid.recommend(
        user_id=11,
        k=3,
        context={"category": "Unknown Category"},
        history=[],
    )
    assert unknown_recs == [10, 20, 30]

    # Empty category falls back to global popularity
    empty_recs = hybrid.recommend(
        user_id=12,
        k=3,
        context={"category": ""},
        history=[],
    )
    assert empty_recs == [10, 20, 30]
    assert popularity.last_context is None


def test_hybrid_infers_preferred_category_for_fallback() -> None:
    content = FakeContentRecommender({1: [10]})
    popularity = FakePopularityRecommender(
        results=[50, 60, 70],
        category_results={"Nail Care": [300, 301, 302]},
    )
    hybrid = HybridRecommender(
        content_recommender=content,  # type: ignore[arg-type]
        popularity_recommender=popularity,  # type: ignore[arg-type]
        item_categories={99: "Nail Care", 88: "Other"},
    )

    history = [
        {"item_id": 99, "rating": 5.0},
        {"item_id": 88, "rating": 5.0},
    ]

    recs = hybrid.recommend(user_id=1, k=3, history=history)
    assert recs == [10, 300, 301]
    assert popularity.last_context == {"category": "Nail Care"}

    batch_recs = hybrid.recommend_batch(user_histories={1: history}, k=3)
    assert batch_recs[1] == recs


def test_hybrid_real_recommenders_compatibility(tmp_path) -> None:
    from datetime import UTC, datetime

    import polars as pl

    from src.recommenders.content_based import ContentBasedRecommender
    from src.recommenders.popularity import PopularityRecommender

    embeddings_path = tmp_path / "item_embeddings.parquet"
    pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "source_item_id": ["A", "B", "C", "D"],
            "embedding_0": [1.0, 0.8, 0.0, 0.0],
            "embedding_1": [0.0, 0.6, 1.0, 0.0],
            "embedding_2": [0.0, 0.0, 0.0, 1.0],
        }
    ).write_parquet(embeddings_path)

    ts = datetime(2026, 1, 1, tzinfo=UTC)
    train = [
        {"user_id": 10, "item_id": 1, "event_type": "review", "rating": 5.0, "event_ts": ts},
        {"user_id": 11, "item_id": 3, "event_type": "review", "rating": 5.0, "event_ts": ts},
        {"user_id": 12, "item_id": 3, "event_type": "review", "rating": 5.0, "event_ts": ts},
        {"user_id": 13, "item_id": 4, "event_type": "review", "rating": 5.0, "event_ts": ts},
    ]
    categories = {1: "Skin Care", 2: "Skin Care", 3: "Hair Care", 4: "Nail Care"}

    content = ContentBasedRecommender(embeddings_path=embeddings_path).fit()
    popularity = PopularityRecommender().fit(train, item_categories=categories)
    hybrid = HybridRecommender(
        content_recommender=content,
        popularity_recommender=popularity,
        item_categories=categories,
    )

    warm_history = [{"item_id": 1, "rating": 5.0, "event_ts": ts}]
    warm_single = hybrid.recommend(user_id=10, k=3, history=warm_history)
    warm_batch = hybrid.recommend_batch(user_histories={10: warm_history}, k=3)[10]
    assert warm_single == warm_batch
    assert 1 not in warm_single
    assert len(warm_single) == 3

    cold_hair = hybrid.recommend(
        user_id=999,
        k=2,
        context={"category": "Hair Care"},
        history=[],
    )
    assert cold_hair[0] == 3
    assert len(cold_hair) == 2


