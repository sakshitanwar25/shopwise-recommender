from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from src.recommenders.content_based import ContentBasedRecommender


def create_test_embeddings(path: Path) -> None:
    embeddings = pl.DataFrame(
        {
            "item_id": [1, 2, 3],
            "source_item_id": ["A", "B", "C"],
            "embedding_0": [1.0, 0.0, 0.0],
            "embedding_1": [0.0, 1.0, 0.0],
            "embedding_2": [0.0, 0.0, 1.0],
        }
    )

    embeddings.write_parquet(path)


def test_content_based_recommends_similar_items(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.parquet"
    create_test_embeddings(embeddings_path)

    recommender = ContentBasedRecommender(
        embeddings_path=embeddings_path,
    )
    recommender.fit()

    history = [
        {
            "item_id": 1,
            "rating": 5.0,
            "event_ts": datetime(
                2026,
                1,
                1,
                tzinfo=UTC,
            ),
        }
    ]

    recommendations = recommender.recommend(
        user_id=100,
        history=history,
        k=2,
    )

    assert len(recommendations) == 2
    assert 1 not in recommendations
    assert set(recommendations) == {2, 3}


def test_content_based_excludes_seen_items(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.parquet"
    create_test_embeddings(embeddings_path)

    recommender = ContentBasedRecommender(
        embeddings_path=embeddings_path,
    )
    recommender.fit()

    history = [
        {
            "item_id": 1,
            "rating": 5.0,
            "event_ts": datetime(
                2026,
                1,
                1,
                tzinfo=UTC,
            ),
        },
        {
            "item_id": 2,
            "rating": 5.0,
            "event_ts": datetime(
                2026,
                1,
                2,
                tzinfo=UTC,
            ),
        },
    ]

    recommendations = recommender.recommend(
        user_id=100,
        history=history,
        k=2,
    )

    assert 1 not in recommendations
    assert 2 not in recommendations
    assert recommendations == [3]


def test_content_based_handles_empty_history(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.parquet"
    create_test_embeddings(embeddings_path)

    recommender = ContentBasedRecommender(
        embeddings_path=embeddings_path,
    )
    recommender.fit()

    recommendations = recommender.recommend(
        user_id=100,
        history=[],
        k=2,
    )

    assert recommendations == [1, 2]


def test_content_based_has_expected_embedding_shape(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.parquet"

    embedding_data = np.eye(3, dtype=np.float32)

    pl.DataFrame(
        {
            "item_id": [1, 2, 3],
            "source_item_id": ["A", "B", "C"],
            **{
                f"embedding_{i}": embedding_data[:, i]
                for i in range(3)
            },
        }
    ).write_parquet(embeddings_path)

    recommender = ContentBasedRecommender(
        embeddings_path=embeddings_path,
    )
    recommender.fit()

    assert recommender.embeddings.shape == (3, 3)
    assert len(recommender.item_ids) == 3
    
def test_content_based_batch_recommendations(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "embeddings.parquet"
    create_test_embeddings(embeddings_path)

    recommender = ContentBasedRecommender(
        embeddings_path=embeddings_path,
    )
    recommender.fit()

    histories = {
        100: [
            {
                "item_id": 1,
                "rating": 5.0,
                "event_ts": datetime(
                    2026,
                    1,
                    1,
                    tzinfo=UTC,
                ),
            },
            {
                "item_id": 2,
                "rating": 5.0,
                "event_ts": datetime(
                    2026,
                    1,
                    2,
                    tzinfo=UTC,
                ),
            },
        ],
    }

    recommendations = recommender.recommend_batch(
        histories,
        k=2,
    )

    assert 100 in recommendations
    assert 1 not in recommendations[100]
    assert 2 not in recommendations[100]
    assert len(recommendations[100]) == 1