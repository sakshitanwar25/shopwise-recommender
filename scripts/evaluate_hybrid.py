
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.evaluation.evaluator import evaluate_recommender
from src.features.categories import load_item_categories
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.popularity import PopularityRecommender

DATA_DIR = Path("data/processed")

EMBEDDINGS_PATH = DATA_DIR / "item_embeddings_v2.parquet"
ITEMS_PATH = DATA_DIR / "enriched_items.parquet"

K = 10
BATCH_SIZE = 64


def load_split(filename: str, split_name: str) -> list[dict[str, object]]:
    return (
        pl.read_parquet(DATA_DIR / filename)
        .with_columns(pl.lit(split_name).alias("split"))
        .to_dicts()
    )


def main() -> None:
    print("Loading temporal interaction splits...")

    train = load_split("train_interactions.parquet", "train")
    validation = load_split("validation_interactions.parquet", "validation")
    test = load_split("test_interactions.parquet", "test")

    all_interactions = train + validation + test

    print(f"Training interactions: {len(train):,}")
    print(f"Validation interactions: {len(validation):,}")
    print(f"Test interactions: {len(test):,}")

    print("\nLoading item categories...")
    item_categories = load_item_categories(
        items_path=ITEMS_PATH,
        include_other=False,
    )
    print(f"Categorized items loaded: {len(item_categories):,}")

    print("\nLoading Content-Based V2...")
    content_recommender = ContentBasedRecommender(
        embeddings_path=EMBEDDINGS_PATH,
    ).fit()

    print("Loading Category-Aware Popularity fallback...")
    popularity_recommender = PopularityRecommender(
        decay_rate=0.001,
    )
    popularity_recommender.fit(
        train,
        item_categories=item_categories,
    )

    print("Initializing Hybrid Recommender...")
    hybrid_recommender = HybridRecommender(
        content_recommender=content_recommender,
        popularity_recommender=popularity_recommender,
        batch_size=BATCH_SIZE,
        item_categories=item_categories,
    )

    print("\n" + "=" * 60)
    print("HYBRID RECOMMENDER EVALUATION")
    print("=" * 60)

    results = []

    for split in ("validation", "test"):
        print(f"\nEvaluating {split.upper()}...")

        metrics = evaluate_recommender(
            interactions=all_interactions,
            recommender=lambda user_id, history, k: [],
            k=K,
            evaluation_split=split,
            batch_recommender=hybrid_recommender.recommend_batch,
        )

        print(f"\n{split.capitalize()} results")
        print("-" * 40)
        print(f"Precision@10    {metrics.precision_at_k:.6f}")
        print(f"Recall@10       {metrics.recall_at_k:.6f}")
        print(f"NDCG@10         {metrics.ndcg_at_k:.6f}")
        print(f"MAP@10          {metrics.map_at_k:.6f}")
        print(f"MRR             {metrics.mrr:.6f}")
        print(f"HitRate@10      {metrics.hit_rate_at_k:.6f}")
        print(f"Users           {metrics.users_evaluated:,}")

        results.append({
            "model": "hybrid_content_v2_popularity",
            "split": split,
            "k": K,
            "precision_at_k": metrics.precision_at_k,
            "recall_at_k": metrics.recall_at_k,
            "ndcg_at_k": metrics.ndcg_at_k,
            "map_at_k": metrics.map_at_k,
            "mrr": metrics.mrr,
            "hit_rate_at_k": metrics.hit_rate_at_k,
            "users_evaluated": metrics.users_evaluated,
        })

    output_path = Path(
        "reports/phase-3/hybrid_metrics.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pl.DataFrame(results).write_csv(output_path)

    print(f"\nHybrid results saved to: {output_path}")


if __name__ == "__main__":
    main()
