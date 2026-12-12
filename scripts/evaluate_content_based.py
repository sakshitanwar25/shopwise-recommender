from __future__ import annotations

from pathlib import Path

import polars as pl

from src.evaluation.evaluator import evaluate_recommender
from src.recommenders.content_based import ContentBasedRecommender

TRAIN_PATH = Path(
    "data/processed/train_interactions.parquet"
)

VALIDATION_PATH = Path(
    "data/processed/validation_interactions.parquet"
)

TEST_PATH = Path(
    "data/processed/test_interactions.parquet"
)

RESULTS_PATH = Path(
    "reports/phase-3/content_based_v2_metrics.csv"
)

EMBEDDINGS_PATH = Path("data/processed/item_embeddings_v2.parquet")

K = 10


def load_split(path: Path, split_name: str) -> pl.DataFrame:
    """Load a temporal split and attach its split label."""
    df = pl.read_parquet(path)

    return df.with_columns(
        pl.lit(split_name).alias("split")
    )


def row_records(df: pl.DataFrame) -> list[dict[str, object]]:
    """Convert interaction rows into evaluator-compatible records."""
    return df.select(
        [
            "user_id",
            "item_id",
            "rating",
            "event_ts",
            "split",
        ]
    ).to_dicts()


def main() -> None:
    print("Loading temporal splits...")
    train = load_split(TRAIN_PATH, "train")
    validation = load_split(
        VALIDATION_PATH,
        "validation",
    )
    test = load_split(TEST_PATH, "test")

    print(f"Train interactions:      {train.height:,}")
    print(f"Validation interactions: {validation.height:,}")
    print(f"Test interactions:       {test.height:,}")

    print()
    print("Loading content-based recommender...")

    recommender = ContentBasedRecommender(
        embeddings_path=EMBEDDINGS_PATH,
    )
    recommender.fit()

    train_records = row_records(train)
    validation_records = row_records(validation)
    test_records = row_records(test)

    all_records = (
        train_records
        + validation_records
        + test_records
    )

    interactions = all_records

    # Build the training history index once.
    # This avoids scanning all training interactions for
    # every evaluated user.
    user_training_history: dict[
        int,
        list[dict[str, object]],
    ] = {}

    for row in train_records:
        user_id = int(row["user_id"])

        user_training_history.setdefault(
            user_id,
            [],
        ).append(row)

    def recommend(
        user_id: int,
        history: list[int],
        k: int,
    ) -> list[int]:
        del history

        history_rows = user_training_history.get(
            user_id,
            [],
        )

        return recommender.recommend(
            user_id=user_id,
            k=k,
            history=history_rows,
        )

    print()
    print("=" * 60)
    print("CONTENT-BASED RECOMMENDER EVALUATION")
    print("=" * 60)
    
    results = []

    for split in ("validation", "test"):
        print()
        print(f"Evaluating {split.upper()}...")

        metrics = evaluate_recommender(
            interactions=interactions,
            recommender=recommend,
            k=K,
            evaluation_split=split,
            batch_recommender=lambda histories, k: (
                recommender.recommend_batch(
                    user_histories=histories,
                    k=k,
                    batch_size=64,
                )
            ),
        )

        print()
        print(f"{split.capitalize()} results")
        print("-" * 40)

        print(f"{'Precision@10':<15} {metrics.precision_at_k:.6f}")
        print(f"{'Recall@10':<15} {metrics.recall_at_k:.6f}")
        print(f"{'NDCG@10':<15} {metrics.ndcg_at_k:.6f}")
        print(f"{'MAP@10':<15} {metrics.map_at_k:.6f}")
        print(f"{'MRR':<15} {metrics.mrr:.6f}")
        print(f"{'HitRate@10':<15} {metrics.hit_rate_at_k:.6f}")
        print(f"{'Users':<15} {metrics.users_evaluated}")
        
        results.append({
            "model": "content_based_v2",
            "embedding_model": "all-MiniLM-L6-v2",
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
        
    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,)

    results_df = pl.DataFrame(results)
    results_df.write_csv(RESULTS_PATH)

    print()
    print(f"Results saved to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()