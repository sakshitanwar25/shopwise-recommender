
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.features.categories import load_item_categories
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.popularity import PopularityRecommender

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/phase-3")

K = 10
SYNTHETIC_USERS = 100
BATCH_SIZE = 64


def main() -> None:
    print("Loading training data and product catalogue...")

    train = pl.read_parquet(
        DATA_DIR / "train_interactions.parquet"
    )

    items = pl.read_parquet(
        DATA_DIR / "enriched_items.parquet"
    )

    real_user_ids = set(
        train["user_id"].cast(pl.Int64).unique().to_list()
    )

    print(f"Training interactions: {train.height:,}")
    print(f"Catalogue items: {items.height:,}")
    print(f"Existing users: {len(real_user_ids):,}")

    print("\nLoading recommenders...")

    item_categories = load_item_categories(
        items_path=DATA_DIR / "enriched_items.parquet",
        include_other=False,
    )

    content = ContentBasedRecommender(
        embeddings_path=DATA_DIR / "item_embeddings_v2.parquet"
    ).fit()

    popularity = PopularityRecommender(
        decay_rate=0.001,
    ).fit(
        train.to_dicts(),
        item_categories=item_categories,
    )

    hybrid = HybridRecommender(
        content_recommender=content,
        popularity_recommender=popularity,
        batch_size=BATCH_SIZE,
        item_categories=item_categories,
    )

    # Negative IDs are synthetic identifiers, not real users.
    cold_start_histories = {
        -(index + 1): []
        for index in range(SYNTHETIC_USERS)
    }

    assert not (
        set(cold_start_histories) & real_user_ids
    ), "Synthetic user IDs overlap with real users."

    print("\nGenerating cold-start recommendations...")

    results = hybrid.recommend_batch(
        user_histories=cold_start_histories,
        k=K,
    )

    catalogue_ids = set(
        items["item_id"].cast(pl.Int64).to_list()
    )

    all_recommendations = [
        item_id
        for recommendations in results.values()
        for item_id in recommendations
    ]

    unique_recommended_items = set(all_recommendations)

    users_with_recommendations = sum(
        bool(recommendations)
        for recommendations in results.values()
    )

    users_with_k = sum(
        len(recommendations) == K
        for recommendations in results.values()
    )

    users_with_duplicates = sum(
        len(recommendations) != len(set(recommendations))
        for recommendations in results.values()
    )

    invalid_item_ids = (
        unique_recommended_items - catalogue_ids
    )

    recommendation_lists = [
        tuple(recommendations)
        for recommendations in results.values()
    ]

    unique_recommendation_lists = set(
        recommendation_lists
    )

    identical_list_users = (
        len(recommendation_lists)
        if len(unique_recommendation_lists) == 1
        else 0
    )

    catalogue_coverage = (
        len(unique_recommended_items) / len(catalogue_ids)
        if catalogue_ids
        else 0.0
    )

    summary = {
        "synthetic_users": SYNTHETIC_USERS,
        "users_with_recommendations": users_with_recommendations,
        "users_with_k_recommendations": users_with_k,
        "total_recommendations": len(all_recommendations),
        "unique_recommended_items": len(unique_recommended_items),
        "catalogue_items": len(catalogue_ids),
        "catalogue_coverage": catalogue_coverage,
        "users_with_duplicates": users_with_duplicates,
        "invalid_item_ids": len(invalid_item_ids),
        "unique_recommendation_lists": len(
            unique_recommendation_lists
        ),
        "users_with_identical_list": identical_list_users,
    }

    print("\n" + "=" * 60)
    print("TRUE COLD-START EVALUATION")
    print("=" * 60)

    for metric, value in summary.items():
        if metric == "catalogue_coverage":
            print(f"{metric}: {value:.4%}")
        else:
            print(f"{metric}: {value:,}")

    print("\nSample recommendations for a new user:")

    sample_user = next(iter(results))

    for rank, item_id in enumerate(
        results[sample_user],
        start=1,
    ):
        print(f"{rank:2}. Item ID: {item_id}")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = REPORT_DIR / "cold_start_evaluation.csv"

    pl.DataFrame([summary]).write_csv(output_path)

    print(f"\nResults saved to: {output_path}")

    print("\nFunctional checks:")

    print(
        "Recommendation availability:",
        "PASSED"
        if users_with_recommendations == SYNTHETIC_USERS
        else "FAILED",
    )

    print(
        "Top-K completeness:",
        "PASSED"
        if users_with_k == SYNTHETIC_USERS
        else "FAILED",
    )

    print(
        "Duplicate exclusion:",
        "PASSED"
        if users_with_duplicates == 0
        else "FAILED",
    )

    print(
        "Catalogue validity:",
        "PASSED"
        if len(invalid_item_ids) == 0
        else "FAILED",
    )

    sample_categories = [
        "Hair Care & Styling",
        "Skin Care",
        "Nail Care",
        "Unknown Category",
    ]
    category_lists = {
        cat: hybrid.recommend(
            user_id=-999,
            k=K,
            context={"category": cat},
            history=[],
        )
        for cat in sample_categories
    }
    print("\nCategory-context cold-start check:")
    for cat, recs in category_lists.items():
        print(f"  {cat:<22}: {len(recs)} items | top3={recs[:3]}")
    distinct_lists = len({tuple(v) for v in category_lists.values()})
    print(f"  Distinct category lists: {distinct_lists} / {len(sample_categories)}")


if __name__ == "__main__":
    main()
