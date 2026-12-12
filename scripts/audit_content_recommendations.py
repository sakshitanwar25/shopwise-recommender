
from __future__ import annotations

import random
from pathlib import Path

import polars as pl

from src.recommenders.content_based import ContentBasedRecommender

TRAIN_PATH = Path("data/processed/train_interactions.parquet")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
ITEMS_PATH = Path("data/processed/enriched_items.parquet")
EMBEDDINGS_PATH = Path("data/processed/item_embeddings_v2.parquet")

K = 10
SAMPLE_USERS = 5
RANDOM_SEED = 42


def main() -> None:
    print("Loading data...")

    train = pl.read_parquet(TRAIN_PATH)
    validation = pl.read_parquet(VALIDATION_PATH)
    items = pl.read_parquet(ITEMS_PATH)

    recommender = ContentBasedRecommender(
        embeddings_path=EMBEDDINGS_PATH,
    )
    recommender.fit()

    # Build training histories.
    history_by_user: dict[int, list[dict[str, object]]] = {}

    for row in train.select(
        ["user_id", "item_id", "rating", "event_ts"]
    ).to_dicts():
        user_id = int(row["user_id"])
        history_by_user.setdefault(user_id, []).append(row)

    # Select users who have validation interactions and
    # at least one positive training rating.
    validation_users = set(
        validation["user_id"].cast(pl.Int64).to_list()
    )

    eligible_users = [
        user_id
        for user_id, history in history_by_user.items()
        if user_id in validation_users
        and any(
            row["rating"] is not None
            and float(row["rating"]) >= 3
            for row in history
        )
    ]

    if not eligible_users:
        raise ValueError("No eligible users found for the audit.")

    rng = random.Random(RANDOM_SEED)
    selected_users = rng.sample(
        eligible_users,
        min(SAMPLE_USERS, len(eligible_users)),
    )

    selected_histories = {
        user_id: history_by_user[user_id]
        for user_id in selected_users
    }

    print(f"Eligible users: {len(eligible_users):,}")
    print(f"Users selected: {len(selected_users)}")

    recommendations = recommender.recommend_batch(
        user_histories=selected_histories,
        k=K,
        batch_size=64,
    )

    # Map item IDs to actual product titles.
    title_by_item = {
        int(row["item_id"]): row["product_title"]
        for row in items.select(
            ["item_id", "product_title"]
        ).to_dicts()
    }

    print("\n" + "=" * 65)
    print("CONTENT-BASED RECOMMENDATION QUALITY AUDIT — V2")
    print("=" * 65)

    total_recommendations = 0
    total_seen_overlaps = 0
    users_with_results = 0

    for user_id in selected_users:
        history = history_by_user[user_id]
        recommended_items = recommendations.get(user_id, [])

        seen_items = {
            int(row["item_id"])
            for row in history
        }

        overlap = seen_items.intersection(recommended_items)

        total_recommendations += len(recommended_items)
        total_seen_overlaps += len(overlap)

        if recommended_items:
            users_with_results += 1

        print(f"\nUSER ID: {user_id}")
        print("-" * 65)

        positive_history = [
            row for row in history
            if row["rating"] is not None
            and float(row["rating"]) >= 3
        ]

        positive_history.sort(
            key=lambda row: row["event_ts"],
            reverse=True,
        )

        print("\nPreviously liked products (latest 5):")

        for row in positive_history[:5]:
            item_id = int(row["item_id"])
            title = title_by_item.get(
                item_id,
                "Unknown product",
            )
            print(
                f"  Rating {row['rating']}: {title}"
            )

        print("\nTop 10 recommendations:")

        for rank, item_id in enumerate(
            recommended_items,
            start=1,
        ):
            title = title_by_item.get(
                item_id,
                "Unknown product",
            )
            print(f"  {rank:2}. {title}")

        print(f"\nRecommendation count: {len(recommended_items)}")
        print(f"Previously seen items recommended: {len(overlap)}")

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)
    print(f"Users inspected: {len(selected_users)}")
    print(f"Users receiving recommendations: {users_with_results}")
    print(f"Total recommendations: {total_recommendations}")
    print(f"Previously seen recommendations: {total_seen_overlaps}")

    if total_recommendations:
        print(
            "Seen-item exclusion: "
            + (
                "PASSED"
                if total_seen_overlaps == 0
                else "FAILED"
            )
        )


if __name__ == "__main__":
    main()
