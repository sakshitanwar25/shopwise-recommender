
from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

METADATA_PATH = Path("data/raw/meta_All_Beauty.jsonl.gz")
ITEMS_PATH = Path("data/processed/items.parquet")


def main() -> None:
    print("Reading metadata sample...")

    samples = []

    with gzip.open(
        METADATA_PATH,
        "rt",
        encoding="utf-8",
    ) as file:
        for _ in range(5):
            line = file.readline()
            if not line:
                break
            samples.append(json.loads(line))

    if not samples:
        raise ValueError("Metadata file is empty")

    print("\nMETADATA FIELDS")
    print("=" * 50)

    for key in samples[0]:
        print(key)

    print("\nSAMPLE PRODUCT")
    print("=" * 50)

    sample = samples[0]

    for key in (
        "parent_asin",
        "title",
        "brand",
        "description",
        "features",
        "categories",
        "main_category",
    ):
        print(f"\n{key}:")
        print(sample.get(key))

    print("\nChecking catalog matching...")

    items = pl.read_parquet(ITEMS_PATH)

    catalog_ids = set(
        items["source_item_id"].cast(pl.String).to_list()
    )

    metadata_ids: set[str] = set()

    with gzip.open(
        METADATA_PATH,
        "rt",
        encoding="utf-8",
    ) as file:
        for line in file:
            row = json.loads(line)

            parent_asin = row.get("parent_asin")

            if parent_asin is not None:
                metadata_ids.add(str(parent_asin))

    matched = catalog_ids & metadata_ids

    print("\nMETADATA MATCHING")
    print("=" * 50)
    print(f"Catalog items:        {len(catalog_ids):,}")
    print(f"Metadata items:       {len(metadata_ids):,}")
    print(f"Matched items:        {len(matched):,}")
    print(
        "Matching coverage:    "
        f"{len(matched) / len(catalog_ids) * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
