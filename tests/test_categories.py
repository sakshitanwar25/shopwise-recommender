from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from src.features.categories import (
    classify_product,
    infer_category,
    load_item_categories,
)


def test_classify_product_matches_justified_refinements() -> None:
    assert classify_product(
        "SUPRENT Nose and Ear Hair Trimmer Nose Hair Remover"
    )[0] == "Other"
    assert classify_product(
        "3D Bracket Lipstick Protection Stand Internal Support"
    )[0] == "Beauty Tools & Accessories"
    assert classify_product(
        "Foot Peel Mask Exfoliating Baby Soft Feet Skin Peeling"
    )[0] == "Skin Care"
    assert classify_product(
        "WET N WILD COLOR ICON NAIL COLOR #BOW IN MY PRESENCE"
    )[0] == "Nail Care"
    assert classify_product(
        "PURRO Soft Clean Towels Makeup Removing Wipes 80 Count"
    )[0] == "Personal Care"
    assert classify_product(
        "Gua Sha Massage Tools & Rose Oil & Vitamin C Serum Set"
    )[0] == "Beauty Tools & Accessories"
    assert classify_product(
        "6 Pieces 2 Oz Travel Spray Bottles Refillable Travel Containers"
    )[0] == "Beauty Tools & Accessories"
    assert classify_product(
        "MyFoot Moisturizing Foot Wipe for After Foot Mask Peel or After Beach, Fresh Cleansing Wet Wipes"
    )[0] == "Personal Care"


def test_infer_category_handles_empty_and_none() -> None:
    assert infer_category(None) == "Other"
    assert infer_category("") == "Other"
    assert infer_category("   ") == "Other"


def test_load_item_categories(tmp_path: Path) -> None:
    items_path = tmp_path / "enriched_items.parquet"
    pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "inferred_category": [
                "Skin Care",
                "Other",
                "Nail Care",
                "",
            ],
        }
    ).write_parquet(items_path)

    all_categories = load_item_categories(items_path=items_path)
    assert all_categories == {1: "Skin Care", 2: "Other", 3: "Nail Care"}

    beauty_only = load_item_categories(
        items_path=items_path,
        include_other=False,
    )
    assert beauty_only == {1: "Skin Care", 3: "Nail Care"}


def test_load_item_categories_errors_on_missing_file_or_column(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.parquet"
    with pytest.raises(FileNotFoundError):
        load_item_categories(items_path=missing_path)

    bad_path = tmp_path / "bad.parquet"
    pl.DataFrame({"item_id": [1, 2]}).write_parquet(bad_path)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_item_categories(items_path=bad_path)
