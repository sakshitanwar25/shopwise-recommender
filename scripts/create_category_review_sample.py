
from pathlib import Path

import polars as pl

INPUT_PATH = Path(
    "reports/phase-3/product_category_audit.csv"
)

OUTPUT_PATH = Path(
    "reports/phase-3/category_manual_review.csv"
)

SAMPLES_PER_CATEGORY = 10
RANDOM_SEED = 42


def main() -> None:
    df = pl.read_csv(INPUT_PATH)

    review_samples = []

    categories = (
        df["inferred_category"]
        .unique()
        .sort()
        .to_list()
    )

    for category in categories:
        category_df = df.filter(
            pl.col("inferred_category") == category
        )

        sample_size = min(
            SAMPLES_PER_CATEGORY,
            category_df.height,
        )

        sample = category_df.sample(
            n=sample_size,
            seed=RANDOM_SEED,
        )

        review_samples.append(sample)

    review_df = pl.concat(review_samples)

    review_df = review_df.with_columns(
        [
            pl.lit("").alias("human_category"),
            pl.lit("").alias("review_notes"),
        ]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_df.write_csv(OUTPUT_PATH)

    print("MANUAL REVIEW SAMPLE CREATED")
    print(f"Products selected: {review_df.height}")
    print(f"Categories: {len(categories)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nSAMPLE DISTRIBUTION")

    print(
        review_df.group_by("inferred_category")
        .agg(pl.len().alias("sample_count"))
        .sort("inferred_category")
    )


if __name__ == "__main__":
    main()
