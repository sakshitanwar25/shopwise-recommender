from __future__ import annotations

import argparse
import tracemalloc
from pathlib import Path

import polars as pl

from src.features.interaction_matrix import (
    DEFAULT_MIN_POSITIVE_RATING,
    VALID_WEIGHTING_STRATEGIES,
    build_interaction_matrix,
)
from src.recommenders.implicit_mf import ImplicitMFRecommender

DEFAULT_TRAIN_PATH = Path("data/processed/train_interactions.parquet")
DEFAULT_OUTPUT_DIR = Path("data/models/implicit_als")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and save an HKV Implicit ALS recommender."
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
        help="Directory to save Implicit ALS model artifacts.",
    )
    parser.add_argument("--factors", type=int, default=64)
    parser.add_argument("--regularization", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=40.0)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--preference-threshold",
        type=float,
        default=DEFAULT_MIN_POSITIVE_RATING,
    )
    parser.add_argument(
        "--confidence-scheme",
        type=str,
        default="confidence_weighted",
        choices=VALID_WEIGHTING_STRATEGIES,
    )
    parser.add_argument("--batch-size", type=int, default=256)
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
        weighting=args.confidence_scheme,  # type: ignore[arg-type]
        min_positive_rating=args.preference_threshold,
    )

    print("\nImplicit ALS Configuration")
    print("=" * 55)
    print(f"Factors:               {args.factors}")
    print(f"Regularization:        {args.regularization}")
    print(f"Confidence alpha:      {args.alpha}")
    print(f"Iterations:            {args.iterations}")
    print(f"Random state:          {args.random_state}")
    print(f"Preference threshold:  {args.preference_threshold}")
    print(f"Confidence scheme:     {args.confidence_scheme}")
    print(f"Matrix shape:          {interaction_data.n_users:,} x {interaction_data.n_items:,}")
    print(f"Positive non-zeros:    {interaction_data.nnz:,}")

    tracemalloc.start()
    recommender = ImplicitMFRecommender(
        factors=args.factors,
        regularization=args.regularization,
        alpha=args.alpha,
        iterations=args.iterations,
        random_state=args.random_state,
        preference_threshold=args.preference_threshold,
        confidence_scheme=args.confidence_scheme,  # type: ignore[arg-type]
        batch_size=args.batch_size,
    )
    recommender.fit(interaction_data, compute_loss=True)
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("\nPer-Iteration Training Log:")
    for idx, (dur, obj) in enumerate(
        zip(
            recommender.iteration_durations,
            recommender.objective_history,
            strict=True,
        ),
        start=1,
    ):
        print(f"  Iter {idx:2d}/{args.iterations} | time={dur:.2f}s | objective={obj:,.2f}")

    recommender.save(args.output_dir)

    print("\nImplicit ALS Training Complete")
    print("=" * 55)
    print(f"User factors shape:    {recommender.user_factors.shape}")
    print(f"Item factors shape:    {recommender.item_factors.shape}")
    print(f"Active users:          {recommender.n_active_users:,}")
    print(f"Active items:          {recommender.n_active_items:,}")
    print(f"Total fit time:        {recommender.fit_duration_seconds:.2f}s")
    print(f"Model footprint:       {recommender.memory_bytes / (1024 * 1024):.2f} MB")
    print(f"Peak traced memory:    {peak_traced_bytes / (1024 * 1024):.2f} MB")
    print(f"Saved artifact to:     {args.output_dir}")


if __name__ == "__main__":
    main()
