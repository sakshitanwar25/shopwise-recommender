from __future__ import annotations

import random
from pathlib import Path

import polars as pl

from src.features.categories import load_item_categories
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.popularity import PopularityRecommender

TRAIN_PATH = Path("data/processed/train_interactions.parquet")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
ITEMS_PATH = Path("data/processed/enriched_items.parquet")
EMBEDDINGS_PATH = Path("data/processed/item_embeddings_v2.parquet")

K = 10
SAMPLE_CONTENT_USERS = 3
SAMPLE_FALLBACK_USERS = 2
RANDOM_SEED = 42


def main() -> None:
    print("Loading data...")

    train = pl.read_parquet(TRAIN_PATH)
    validation = pl.read_parquet(VALIDATION_PATH)
    items = pl.read_parquet(ITEMS_PATH)
    item_categories = load_item_categories(
        items_path=ITEMS_PATH,
        include_other=False,
    )

    content_recommender = ContentBasedRecommender(
        embeddings_path=EMBEDDINGS_PATH,
    )
    content_recommender.fit()

    popularity_recommender = PopularityRecommender(
        decay_rate=0.001,
    )
    popularity_recommender.fit(
        train.to_dicts(),
        item_categories=item_categories,
    )

    hybrid_recommender = HybridRecommender(
        content_recommender=content_recommender,
        popularity_recommender=popularity_recommender,
        batch_size=64,
        item_categories=item_categories,
    )

    history_by_user: dict[int, list[dict[str, object]]] = {}

    for row in train.select(
        ["user_id", "item_id", "rating", "event_ts"]
    ).to_dicts():
        user_id = int(row["user_id"])
        history_by_user.setdefault(user_id, []).append(row)

    validation_users = set(
        validation["user_id"].cast(pl.Int64).to_list()
    )

    eligible_users = {
        user_id: history
        for user_id, history in history_by_user.items()
        if user_id in validation_users
    }

    # A usable content profile requires at least one
    # interaction with a positive profile weight.
    content_candidates = [
        user_id
        for user_id, history in eligible_users.items()
        if any(
            row["rating"] is None
            or float(row["rating"]) >= 3
            for row in history
        )
    ]

    fallback_candidates = [
        user_id
        for user_id, history in eligible_users.items()
        if all(
            row["rating"] is not None
            and float(row["rating"]) < 3
            for row in history
        )
    ]

    rng = random.Random(RANDOM_SEED)

    selected_content = rng.sample(
        content_candidates,
        min(SAMPLE_CONTENT_USERS, len(content_candidates)),
    )

    selected_fallback = rng.sample(
        fallback_candidates,
        min(SAMPLE_FALLBACK_USERS, len(fallback_candidates)),
    )

    selected_users = selected_content + selected_fallback

    if not selected_users:
        raise ValueError("No eligible users found for the audit.")

    selected_histories = {
        user_id: eligible_users[user_id]
        for user_id in selected_users
    }

    print(f"Eligible users: {len(eligible_users):,}")
    print(f"Content-profile candidates: {len(content_candidates):,}")
    print(f"Fallback candidates: {len(fallback_candidates):,}")
    print(f"Users selected: {len(selected_users)}")

    content_results = content_recommender.recommend_batch(
        user_histories=selected_histories,
        k=K,
        batch_size=64,
    )

    hybrid_results = hybrid_recommender.recommend_batch(
        user_histories=selected_histories,
        k=K,
    )

    recommendation_sources: dict[int, str] = {}
    consistency_matches = 0

    for user_id, history_rows in selected_histories.items():
        single_recs = hybrid_recommender.recommend(
            user_id=user_id,
            k=K,
            history=history_rows,
        )
        if single_recs == hybrid_results[user_id]:
            consistency_matches += 1

        content_count = len(content_results.get(user_id, []))
        total_count = len(hybrid_results[user_id])

        if content_count >= K:
            recommendation_sources[user_id] = "Content"
        elif content_count > 0 and total_count > content_count:
            recommendation_sources[user_id] = "Content + Popularity"
        elif total_count > 0:
            recommendation_sources[user_id] = "Popularity"
        else:
            recommendation_sources[user_id] = "No recommendations"

    title_by_item = {
        int(row["item_id"]): row["product_title"]
        for row in items.select(
            ["item_id", "product_title"]
        ).to_dicts()
    }

    print("\n" + "=" * 65)
    print("HYBRID RECOMMENDATION QUALITY AUDIT")
    print("=" * 65)

    total_recommendations = 0
    total_seen_overlaps = 0
    total_duplicates = 0
    users_with_results = 0
    users_with_ten = 0

    for user_id in selected_users:
        history = selected_histories[user_id]
        recommendations = hybrid_results[user_id]

        seen_items = {
            int(row["item_id"])
            for row in history
        }

        overlap = seen_items.intersection(recommendations)
        duplicates = len(recommendations) - len(set(recommendations))

        total_recommendations += len(recommendations)
        total_seen_overlaps += len(overlap)
        total_duplicates += duplicates

        if recommendations:
            users_with_results += 1

        if len(recommendations) == K:
            users_with_ten += 1

        print(f"\nUSER ID: {user_id}")
        print("-" * 65)
        print(f"Recommendation source: {recommendation_sources[user_id]}")

        positive_history = [
            row for row in history
            if row["rating"] is not None
            and float(row["rating"]) >= 3
        ]

        print("\nPreviously liked products (latest 5):")

        positive_history.sort(
            key=lambda row: row["event_ts"],
            reverse=True,
        )

        for row in positive_history[:5]:
            item_id = int(row["item_id"])
            title = title_by_item.get(item_id, "Unknown product")
            print(f"  Rating {row['rating']}: {title}")

        print("\nTop recommendations:")

        for rank, item_id in enumerate(recommendations, start=1):
            title = title_by_item.get(item_id, "Unknown product")
            print(f"  {rank:2}. {title}")

        print(f"\nRecommendation count: {len(recommendations)}")
        print(f"Previously seen items recommended: {len(overlap)}")
        print(f"Duplicate recommendations: {duplicates}")

    content_only = sum(
        source == "Content"
        for source in recommendation_sources.values()
    )
    popularity_only = sum(
        source == "Popularity"
        for source in recommendation_sources.values()
    )
    combined = sum(
        source == "Content + Popularity"
        for source in recommendation_sources.values()
    )

    print("\n" + "=" * 65)
    print("HYBRID AUDIT SUMMARY")
    print("=" * 65)
    print(f"Users inspected: {len(selected_users)}")
    print(f"Content-only users: {content_only}")
    print(f"Popularity-only users: {popularity_only}")
    print(f"Content + Popularity users: {combined}")
    print(f"Users receiving recommendations: {users_with_results}")
    print(f"Users receiving exactly {K}: {users_with_ten}")
    print(f"Total recommendations: {total_recommendations}")
    print(f"Seen-item overlaps: {total_seen_overlaps}")
    print(f"Duplicate recommendations: {total_duplicates}")
    print(
        f"Single-user vs batch consistency: "
        f"{consistency_matches}/{len(selected_users)}"
    )

    print(
        "\nSeen-item exclusion: "
        + ("PASSED" if total_seen_overlaps == 0 else "FAILED")
    )
    print(
        "Duplicate check: "
        + ("PASSED" if total_duplicates == 0 else "FAILED")
    )
    print(
        "Single-user/batch parity: "
        + (
            "PASSED"
            if consistency_matches == len(selected_users)
            else "FAILED"
        )
    )


if __name__ == "__main__":
    main()
