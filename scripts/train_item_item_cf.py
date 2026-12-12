from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.features.interaction_matrix import (
    VALID_WEIGHTING_STRATEGIES,
    build_interaction_matrix,
)
from src.recommenders.item_item_cf import (
    VALID_SIMILARITY_METRICS,
    ItemItemCFRecommender,
)

DEFAULT_TRAIN_PATH = Path("data/processed/train_interactions.parquet")
DEFAULT_OUTPUT_DIR = Path("data/models/item_item_cf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and save an Item-Item Collaborative Filtering model."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to training interactions Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save Item-Item CF artifacts.",
    )
    parser.add_argument(
        "--weighting",
        type=str,
        default="confidence_weighted",
        choices=VALID_WEIGHTING_STRATEGIES,
        help="Interaction weighting strategy.",
    )
    parser.add_argument(
        "--similarity",
        type=str,
        default="shrinkage_cooccurrence",
        choices=VALID_SIMILARITY_METRICS,
        help="Item-item similarity metric.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Maximum similar neighbors retained per item.",
    )
    parser.add_argument(
        "--min-cooccurrence",
        type=int,
        default=1,
        help="Minimum overlapping users required between two items.",
    )
    parser.add_argument(
        "--shrinkage",
        type=float,
        default=10.0,
        help="Shrinkage factor applied to low-cooccurrence similarities.",
    )
    parser.add_argument(
        "--normalize-scores",
        action="store_true",
        help="Normalize candidate scores by sum of neighbor similarities.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for recommend_batch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.train_path.exists():
        raise FileNotFoundError(f"Training file not found: {args.train_path}")

    print(f"Loading training interactions from {args.train_path}...")
    train_df = pl.read_parquet(args.train_path)
    print(f"Loaded {train_df.height:,} training rows.")

    interaction_data = build_interaction_matrix(
        train_df,
        weighting=args.weighting,  # type: ignore[arg-type]
    )

    recommender = ItemItemCFRecommender(
        similarity_metric=args.similarity,  # type: ignore[arg-type]
        top_n_neighbors=args.top_n,
        min_cooccurrence=args.min_cooccurrence,
        shrinkage=args.shrinkage,
        normalize_scores=args.normalize_scores,
        batch_size=args.batch_size,
    )
    recommender.fit(interaction_data)

    recommender.save(args.output_dir)

    items_with_neighbors = int(
        (recommender.similarity_matrix.getnnz(axis=1) > 0).sum()
    )
    mem_mb = recommender.memory_bytes / (1024 * 1024)

    print("\nItem-Item CF Training Complete")
    print("=" * 50)
    print(f"Weighting:            {args.weighting}")
    print(f"Similarity metric:    {args.similarity}")
    print(f"Top-N neighbors:      {args.top_n}")
    print(f"Min co-occurrence:    {args.min_cooccurrence}")
    print(f"Shrinkage:            {args.shrinkage}")
    print(f"Normalize scores:     {args.normalize_scores}")
    print(f"Items in catalog:     {recommender.n_items:,}")
    print(f"Items with neighbors: {items_with_neighbors:,}")
    print(f"Retained edges:       {recommender.n_edges:,}")
    print(f"Fit time:             {recommender.fit_duration_seconds:.3f}s")
    print(f"Memory footprint:     {mem_mb:.2f} MB")
    print(f"Saved artifact to:    {args.output_dir}")


if __name__ == "__main__":
    main()
