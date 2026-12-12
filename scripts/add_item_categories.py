from __future__ import annotations

from pathlib import Path

import polars as pl

from src.features.categories import infer_category

ENRICHED_ITEMS_PATH = Path("data/processed/enriched_items.parquet")


def add_inferred_categories(
    items_path: Path = ENRICHED_ITEMS_PATH,
) -> pl.DataFrame:
    """Persist inferred_category to enriched_items.parquet using stable item_id."""
    existing = pl.read_parquet(items_path)
    original_rows = existing.height

    if existing["item_id"].n_unique() != original_rows:
        raise ValueError("Duplicate item_id values detected in enriched_items.parquet")

    base = existing.drop("inferred_category") if "inferred_category" in existing.columns else existing

    categories = base.select(["item_id", "product_title"]).with_columns(
        pl.col("product_title")
        .fill_null("")
        .map_elements(infer_category, return_dtype=pl.String)
        .alias("inferred_category")
    ).select(["item_id", "inferred_category"])

    updated = base.join(categories, on="item_id", how="left")

    if updated.height != original_rows:
        raise ValueError(
            f"Row count mismatch after category join: {updated.height} != {original_rows}"
        )

    if updated["item_id"].n_unique() != original_rows:
        raise ValueError("Duplicate item_id values after category join")

    missing_labels = updated.filter(
        pl.col("inferred_category").is_null()
        | (pl.col("inferred_category").str.strip_chars() == "")
    ).height

    if missing_labels > 0:
        raise ValueError(f"Found {missing_labels} items with missing inferred_category")

    updated.write_parquet(items_path)
    return updated


def main() -> None:
    updated = add_inferred_categories(ENRICHED_ITEMS_PATH)

    counts = (
        updated.group_by("inferred_category")
        .agg(pl.len().alias("items"))
        .sort("items", descending=True)
        .with_columns(
            (pl.col("items") / updated.height * 100)
            .round(2)
            .alias("percentage")
        )
    )

    print(f"Updated catalog: {ENRICHED_ITEMS_PATH}")
    print(f"Total rows: {updated.height:,}")
    print(f"Unique item_ids: {updated['item_id'].n_unique():,}")
    print(f"Columns ({len(updated.columns)}): {updated.columns}")
    print("\nCategory distribution:")
    print(counts)


if __name__ == "__main__":
    main()
