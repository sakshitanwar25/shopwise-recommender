
from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

from src.features.categories import infer_category

ITEMS_PATH = Path("data/processed/items.parquet")
METADATA_PATH = Path("data/raw/meta_All_Beauty.jsonl.gz")
OUTPUT_PATH = Path("data/processed/enriched_items.parquet")


def clean_text_list(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, list):
        parts = [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
        return " ".join(parts)

    if isinstance(value, dict):
        return " ".join(
            f"{key}: {item}"
            for key, item in value.items()
            if item is not None
        )

    return str(value).strip()


def main() -> None:
    print("Loading item catalog...")
    items = pl.read_parquet(ITEMS_PATH)

    catalog_ids = set(
        items["source_item_id"].cast(pl.String).to_list()
    )

    print(f"Catalog items: {len(catalog_ids):,}")

    metadata_records: list[dict[str, object]] = []

    print("Reading product metadata...")

    with gzip.open(
        METADATA_PATH,
        "rt",
        encoding="utf-8",
    ) as file:
        for line in file:
            record = json.loads(line)

            parent_asin = record.get("parent_asin")

            if parent_asin is None:
                continue

            parent_asin = str(parent_asin)

            if parent_asin not in catalog_ids:
                continue

            metadata_records.append(
                {
                    "source_item_id": parent_asin,
                    "product_title": clean_text_list(
                        record.get("title")
                    ),
                    "product_description": clean_text_list(
                        record.get("description")
                    ),
                    "product_features": clean_text_list(
                        record.get("features")
                    ),
                    "main_category": clean_text_list(
                        record.get("main_category")
                    ),
                    "product_details": clean_text_list(
                        record.get("details")
                    ),
                    "price": record.get("price"),
                    "average_rating": record.get(
                        "average_rating"
                    ),
                    "rating_number": record.get(
                        "rating_number"
                    ),
                }
            )

    print(f"Matched metadata rows: {len(metadata_records):,}")

    metadata = pl.DataFrame(metadata_records)

    # Deduplicate metadata IDs defensively.
    metadata = metadata.unique(
        subset=["source_item_id"],
        keep="first",
    )

    enriched = items.join(
        metadata,
        on="source_item_id",
        how="left",
    ).with_columns(
        pl.col("product_title")
        .fill_null("")
        .map_elements(infer_category, return_dtype=pl.String)
        .alias("inferred_category")
    )

    print("\nFIELD COVERAGE")
    print("=" * 50)

    for column in (
        "product_title",
        "product_description",
        "product_features",
        "main_category",
        "product_details",
    ):
        coverage = enriched.filter(
            pl.col(column).is_not_null()
            & (pl.col(column).cast(pl.String).str.strip_chars() != "")
        ).height

        print(
            f"{column:<25} "
            f"{coverage:>8,} / {enriched.height:,} "
            f"({coverage / enriched.height * 100:.2f}%)"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    enriched.write_parquet(OUTPUT_PATH)

    print("\nENRICHMENT COMPLETE")
    print("=" * 50)
    print(f"Rows: {enriched.height:,}")
    print(f"Columns: {enriched.columns}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nSAMPLE ENRICHED PRODUCTS")
    print("=" * 50)

    for row in enriched.select(
        [
            "item_id",
            "product_title",
            "product_description",
            "product_features",
            "main_category",
        ]
    ).head(5).to_dicts():
        print("\n")
        for key, value in row.items():
            print(f"{key}: {str(value)[:300]}")


if __name__ == "__main__":
    main()
