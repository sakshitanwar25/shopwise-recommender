
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.recommenders.content_based import ContentBasedRecommender

TRAIN_PATH = Path("data/processed/train_interactions.parquet")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
TEST_PATH = Path("data/processed/test_interactions.parquet")
ITEMS_PATH = Path("data/processed/items.parquet")
EMBEDDINGS_PATH = Path("data/processed/item_embeddings.parquet")

K = 10
BATCH_SIZE = 64
SAMPLE_USERS = 3


def load_split(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def main() -> None:
    print("Loading datasets...")
    train = load_split(TRAIN_PATH)
    validation = load_split(VALIDATION_PATH)
    test = load_split(TEST_PATH)
    items = pl.read_parquet(ITEMS_PATH)

    print("Loading recommender...")
    recommender = ContentBasedRecommender(
        embeddings_path=EMBEDDINGS_PATH
    )
    recommender.fit()

    catalog_ids = set(recommender.item_ids.tolist())
    item_titles = {
        int(row["item_id"]): row["title"]
        for row in items.select(["item_id", "title"]).to_dicts()
    }

    train_histories: dict[int, list[dict[str, object]]] = {}

    for row in train.select(
        ["user_id", "item_id", "rating", "event_ts"]
    ).to_dicts():
        user_id = int(row["user_id"])
        train_histories.setdefault(user_id, []).append(row)

    print()
    print("=" * 60)
    print("CONTENT-BASED DIAGNOSTICS")
    print("=" * 60)

    print(f"Embedding catalog: {len(catalog_ids):,} items")
    print(f"Training users:    {len(train_histories):,}")

    for split_name, split_df in (
        ("VALIDATION", validation),
        ("TEST", test),
    ):
        print()
        print("-" * 60)
        print(f"{split_name} DIAGNOSTICS")
        print("-" * 60)

        held_out = split_df.select(
            ["user_id", "item_id"]
        ).to_dicts()

        held_out_items_by_user: dict[int, set[int]] = {}

        for row in held_out:
            user_id = int(row["user_id"])
            item_id = int(row["item_id"])

            held_out_items_by_user.setdefault(
                user_id, set()
            ).add(item_id)

        split_item_ids = {
            int(row["item_id"])
            for row in held_out
        }

        overlapping_items = split_item_ids & catalog_ids

        eligible_users = {
            user_id
            for user_id in held_out_items_by_user
            if user_id in train_histories
        }

        eligible_histories = {
            user_id: train_histories[user_id]
            for user_id in eligible_users
        }

        recommendations = recommender.recommend_batch(
            user_histories=eligible_histories,
            k=K,
            batch_size=BATCH_SIZE,
        )

        users_with_recommendations = len(recommendations)

        recommendation_lengths = [
            len(recs)
            for recs in recommendations.values()
        ]

        users_with_10 = sum(
            len(recs) == K
            for recs in recommendations.values()
        )

        users_with_any = sum(
            len(recs) > 0
            for recs in recommendations.values()
        )

        print(f"Held-out users:               {len(held_out_items_by_user):,}")
        print(f"Users with train history:      {len(eligible_users):,}")
        print(f"Users with usable profiles:   {users_with_recommendations:,}")
        print(f"Users receiving recommendations: {users_with_any:,}")
        print(f"Users receiving 10 items:     {users_with_10:,}")

        if recommendation_lengths:
            print(
                "Average recommendation count:  "
                f"{sum(recommendation_lengths) / len(recommendation_lengths):.2f}"
            )

        print()
        print(f"Unique held-out items:         {len(split_item_ids):,}")
        print(f"Items in embedding catalog:    {len(overlapping_items):,}")
        print(
            "Catalog coverage:              "
            f"{len(overlapping_items) / len(split_item_ids) * 100:.2f}%"
            if split_item_ids
            else "Catalog coverage:              N/A"
        )

        print()
        print("SAMPLE RECOMMENDATIONS")
        print("=" * 40)

        sampled_users = list(recommendations.keys())[
            :SAMPLE_USERS
        ]

        for user_id in sampled_users:
            history = train_histories[user_id]
            recs = recommendations[user_id]

            print()
            print(f"User ID: {user_id}")

            print("Historical items:")
            for row in history[-5:]:
                item_id = int(row["item_id"])
                title = item_titles.get(
                    item_id, "Unknown title"
                )
                rating = row.get("rating")
                print(
                    f"  Rating={rating} | "
                    f"{title[:100]}"
                )

            print("Recommended items:")
            for item_id in recs[:K]:
                title = item_titles.get(
                    int(item_id), "Unknown title"
                )
                print(f"  {title[:100]}")


if __name__ == "__main__":
    main()
