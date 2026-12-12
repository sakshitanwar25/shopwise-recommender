
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer

ITEMS_PATH = Path("data/processed/enriched_items.parquet")
OUTPUT_PATH = Path("data/processed/item_embeddings_v2.parquet")

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 64

def build_item_text(row: dict) -> str:
    """Build a semantic text representation from product metadata."""
    fields = []

    title = row.get("product_title")
    if title:
        fields.append(f"Product: {title}")

    category = row.get("main_category")
    if category:
        fields.append(f"Category: {category}")

    features = row.get("product_features")
    if features:
        fields.append(f"Features: {features[:1500]}")

    description = row.get("product_description")
    if description:
        fields.append(f"Description: {description[:2000]}")

    details = row.get("product_details")
    if details:
        details = str(details)

        # Exclude packaging dimensions while retaining other attributes.
        details = re.sub(
            r"(?:Package Dimensions|Product Dimensions):.*?"
            r"(?=(?:[A-Z][A-Za-z /()_-]{1,40}:)|$)",
            "",
            details,
            flags=re.IGNORECASE,
        )

        details = re.sub(r"\s+", " ", details).strip()

        if details:
            fields.append(f"Attributes: {details[:1000]}")

    return " ".join(fields).strip()

def generate_embeddings(
    items: pl.DataFrame,
    model: SentenceTransformer,
) -> np.ndarray:
    """Generate normalized embeddings from enriched product metadata."""
    rows = items.to_dicts()
    texts = [build_item_text(row) for row in rows]

    empty_count = sum(not text for text in texts)

    if empty_count:
        raise ValueError(
            f"{empty_count:,} items have empty text representations."
        )

    print(f"Text representations generated: {len(texts):,}")
    print("\nSample product representations:")
    for text in texts[:5]:
        print(f"\n{text[:500]}")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings.astype(np.float32)

def main() -> None:
    print(f"Loading items from {ITEMS_PATH}...")

    items = pl.read_parquet(ITEMS_PATH)

    required_columns = {
        "item_id",
        "source_item_id",
        "product_title",
        "main_category",
        "product_features",
        "product_description",
        "product_details",
    }

    missing_columns = required_columns - set(items.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if items["item_id"].n_unique() != items.height:
        raise ValueError("Duplicate item_id values found.")

    print(f"Items loaded: {items.height:,}")
    print(f"Loading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    embeddings = generate_embeddings(items, model)

    expected_dimension = model.get_sentence_embedding_dimension()

    if embeddings.shape != (items.height, expected_dimension):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}; "
            f"expected ({items.height}, {expected_dimension})"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    embedding_columns = [
        f"embedding_{index}"
        for index in range(expected_dimension)
    ]

    embedding_df = pl.DataFrame(
        embeddings,
        schema=embedding_columns,
    )

    output = pl.concat(
        [
            items.select(["item_id", "source_item_id"]),
            embedding_df,
        ],
        how="horizontal",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(OUTPUT_PATH)

    print("\nEmbedding generation complete")
    print("=" * 45)
    print(f"Items: {output.height:,}")
    print(f"Dimensions: {expected_dimension}")
    print(f"Data type: {embeddings.dtype}")
    print(f"Output: {OUTPUT_PATH}")

    # Verify the saved Parquet file.
    saved = pl.read_parquet(OUTPUT_PATH)
    print(f"Saved rows: {saved.height:,}")
    print(f"Saved columns: {saved.width}")
    print("Verification: PASSED")

if __name__ == "__main__":
    main()