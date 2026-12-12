
from pathlib import Path

import polars as pl

from src.features.categories import classify_product

INPUT_PATH = Path("data/processed/enriched_items.parquet")
OUTPUT_PATH = Path("reports/phase-3/product_category_audit.csv")


def main() -> None:
    df = pl.read_parquet(INPUT_PATH)

    df = df.with_columns(
        pl.col("product_title")
        .fill_null("")
        .map_elements(
            classify_product,
            return_dtype=pl.Struct(
                {
                    "category": pl.String,
                    "matched_keyword": pl.String,
                }
            ),
        )
        .alias("classification")
    )

    df = df.with_columns(
        [
            pl.col("classification")
            .struct.field("category")
            .alias("inferred_category"),
            pl.col("classification")
            .struct.field("matched_keyword")
            .alias("matched_keyword"),
        ]
    ).drop("classification")

    counts = (
        df.group_by("inferred_category")
        .agg(pl.len().alias("items"))
        .sort("items", descending=True)
        .with_columns(
            (pl.col("items") / df.height * 100)
            .round(2)
            .alias("percentage")
        )
    )

    classified = df.filter(
        pl.col("inferred_category") != "Other"
    )

    coverage = classified.height / df.height * 100

    print("\nCATEGORY DISTRIBUTION")
    print(counts)

    print(f"\nTotal products: {df.height:,}")
    print(f"Classified products: {classified.height:,}")
    print(f"Other products: {df.height - classified.height:,}")
    print(f"Classification coverage: {coverage:.2f}%")

    print("\nSAMPLE PRODUCTS BY CATEGORY")

    for category in counts["inferred_category"].to_list():
        print(f"\n--- {category} ---")

        samples = (
            df.filter(pl.col("inferred_category") == category)
            .select(["product_title", "matched_keyword"])
            .head(5)
        )

        for row in samples.iter_rows(named=True):
            print(
                f"- {row['product_title']} "
                f"| Matched: {row['matched_keyword']}"
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.select(
        [
            "item_id",
            "product_title",
            "inferred_category",
            "matched_keyword",
        ]
    ).write_csv(OUTPUT_PATH)

    print(f"\nAudit saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
