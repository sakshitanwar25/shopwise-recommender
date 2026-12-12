from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.features.interaction_matrix import (
    VALID_WEIGHTING_STRATEGIES,
    build_interaction_matrix,
)

TRAIN_PATH = Path("data/processed/train_interactions.parquet")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
DEFAULT_OUTPUT_DIR = Path("data/models/interaction_matrix")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and compare sparse user-item interaction matrices."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=TRAIN_PATH,
        help="Path to training interactions Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the selected interaction matrix artifact is saved.",
    )
    parser.add_argument(
        "--weighting",
        type=str,
        default="confidence_weighted",
        choices=VALID_WEIGHTING_STRATEGIES,
        help="Primary weighting strategy to persist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading training interactions from {args.train_path}...")
    train_df = pl.read_parquet(args.train_path)
    print(f"Loaded {train_df.height:,} training rows.")

    val_warm_users: set[int] = set()
    if VALIDATION_PATH.exists():
        val_df = pl.read_parquet(VALIDATION_PATH, columns=["user_id"])
        train_users = set(train_df["user_id"].cast(pl.Int64).to_list())
        val_warm_users = set(val_df["user_id"].cast(pl.Int64).to_list()) & train_users

    print("\nComparing weighting strategies on training split:")
    print("-" * 105)
    print(
        f"{'Strategy':<22} {'Shape':<18} {'NNZ':>10} {'Active U':>10} "
        f"{'Active I':>10} {'Mean Wt':>9} {'Mem (MB)':>9} {'Val Warm Cov':>14}"
    )
    print("-" * 105)

    selected_artifact = None

    for strategy in VALID_WEIGHTING_STRATEGIES:
        t0 = time.perf_counter()
        data = build_interaction_matrix(
            train_df,
            weighting=strategy,  # type: ignore[arg-type]
        )
        elapsed = time.perf_counter() - t0
        summary = data.summary()

        val_cov_str = "N/A"
        if val_warm_users:
            row_nnz = np.diff(data.matrix.indptr)
            covered = sum(
                1
                for uid in val_warm_users
                if (idx := data.user_index(uid)) is not None and row_nnz[idx] > 0
            )
            val_cov_str = f"{covered:,}/{len(val_warm_users):,}"

        shape_str = f"{summary['n_users']:,}x{summary['n_items']:,}"
        print(
            f"{strategy:<22} {shape_str:<18} {summary['nnz']:>10,} "
            f"{summary['active_users']:>10,} {summary['active_items']:>10,} "
            f"{summary['mean_weight']:>9.3f} {summary['memory_mb']:>9.2f} "
            f"{val_cov_str:>14}  ({elapsed:.2f}s)"
        )

        if strategy == args.weighting:
            selected_artifact = data

    if selected_artifact is None:
        raise RuntimeError(f"Selected strategy {args.weighting} was not built.")

    selected_artifact.save(args.output_dir)
    print(f"\nSaved {args.weighting} interaction matrix artifact to: {args.output_dir}")
    print(f"Summary: {selected_artifact.summary()}")


if __name__ == "__main__":
    main()
