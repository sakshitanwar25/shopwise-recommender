from __future__ import annotations

from pathlib import Path

import polars as pl

DEFAULT_ENRICHED_ITEMS_PATH = Path("data/processed/enriched_items.parquet")

CATEGORY_RULES: dict[str, list[str]] = {
    "Hair Removal": [
        "hair removal",
        "hair remover",
        "waxing kit",
        "wax heater",
        "wax warmer",
        "depilatory",
        "wax strips",
        "wax beads",
        "epilator",
        "hair eraser",
        "hair inhibitor",
    ],
    "Beauty Tools & Accessories": [
        "vanity mirror",
        "makeup mirror",
        "beauty mirror",
        "cosmetic mirror",
        "scalp massager",
        "facial roller",
        "jade roller",
        "ice roller",
        "ice globes",
        "gua sha",
        "gua sha tool",
        "gua sha massage",
        "beauty sponge",
        "makeup sponge",
        "makeup puff",
        "makeup applicator",
        "eyelash curler",
        "lipstick protector",
        "face mask mixing bowl",
        "mask mixing tool",
        "mixing bowl set",
    ],
    "Nail Care": [
        "nail polish",
        "nail color",
        "nail colour",
        "nail art",
        "nail file",
        "nail glue",
        "manicure",
        "pedicure",
        "gel nail",
        "nail tips",
        "nail stickers",
        "gel strips",
        "fake nails",
        "false nails",
        "press on nail",
        "press-on nail",
        "artificial nails",
        "nail drill",
        "nail buffer",
        "nail stamper",
    ],
    "Eye Makeup": [
        "false lashes",
        "false eyelashes",
        "eyelashes",
        "eyelash",
        "mascara",
        "eyeliner",
        "eyeshadow",
        "eye shadow",
        "eyebrow gel",
        "eyebrow pencil",
        "brow pencil",
        "brow kit",
    ],
    "Hair Care & Styling": [
        "hair brush",
        "hair comb",
        "hair clip",
        "hair clips",
        "hair tie",
        "hair ties",
        "hair band",
        "headband",
        "wig",
        "wigs",
        "hair extension",
        "hair extensions",
        "hair weave",
        "hair closure",
        "lace closure",
        "braiding hair",
        "hair straightener",
        "hair curler",
        "curling iron",
        "hair dryer",
        "hair oil",
        "shampoo",
        "conditioner",
        "hair spray",
        "hair gel",
        "dreadlock",
        "lace front",
        "hair bundle",
        "hair bundles",
        "conditioning heat cap",
        "steamer cap",
        "baby hair tattoo",
        "hairstyling",
    ],
    "Skin Care": [
        "moisturizer",
        "moisturiser",
        "face cream",
        "skin cream",
        "facial cleanser",
        "face wash",
        "serum",
        "retinol",
        "facial mask",
        "face mask sheet",
        "foot peel mask",
        "foot peel",
        "foot peeling",
        "eye patch",
        "eye patches",
        "toner",
        "rosehip oil",
        "sunscreen",
        "sunblock",
        "body butter",
        "skincare",
        "skin care",
    ],
    "Makeup": [
        "lipstick",
        "lip gloss",
        "lip balm",
        "lip color",
        "lip colour",
        "foundation",
        "concealer",
        "blush",
        "bronzer",
        "highlighter",
        "makeup brush",
        "makeup brushes",
        "makeup kit",
        "makeup palette",
        "primer",
        "lip liner",
        "face paint",
        "cc cream",
        "bb cream",
    ],
    "Fragrance & Deodorants": [
        "eau de parfum",
        "eau de toilette",
        "perfume",
        "fragrance",
        "deodorant",
        "body spray",
        "cologne",
    ],
    "Personal Care": [
        "baby wipe",
        "baby wipes",
        "wet wipes",
        "makeup removing wipes",
        "makeup remover wipes",
        "cleansing wipes",
        "facial wipes",
        "moist towelettes",
        "cotton pad",
        "cotton balls",
        "personal hygiene",
    ],
}

# Exclusions are checked before category rules to prevent false positives.
EXCLUSIONS: list[str] = [
    "camera lens",
    "face shield",
    "neck gaiter",
    "bandana",
    "protective face",
    "eyelash packaging",
    "perfume roller bottle",
    "refillable bottle",
    "pump dispenser",
    "soap making",
    "candle making",
    "crib mattress",
    "card deck",
    "inspirational cards",
    "nurse headband",
    "ear saver headband",
    "beard pencil",
    "beard filler",
    "body jewelry",
    "body jewellery",
    "eyebrow piercing",
    "cat dog hair",
    "dog hair deshedding",
    "arm harness",
    "slave chain",
    "upper armband",
    "nose and ear hair",
    "nose hair trimmer",
    "ear hair trimmer",
    "nose hair remover",
]

BEAUTY_TOOL_OVERRIDES: list[str] = [
    "lipstick protector",
    "lipstick protection stand",
    "lipstick protection",
    "face mask mixing bowl",
    "mask mixing bowl",
    "mixing tool set",
    "travel spray bottle",
    "fine mist spray bottle",
    "refillable travel container",
]


def classify_product(text: str | None) -> tuple[str, str]:
    """Classify a product title into a beauty category and matched keyword."""
    if not text:
        return "Other", ""

    normalized = text.lower().strip()
    if not normalized:
        return "Other", ""

    if any(term in normalized for term in EXCLUSIONS):
        return "Other", ""

    if any(term in normalized for term in BEAUTY_TOOL_OVERRIDES):
        return "Beauty Tools & Accessories", "beauty tool"

    if any(
        term in normalized
        for term in ("makeup brush set", "makeup brushes set")
    ):
        return "Makeup", "makeup brush"

    if any(
        term in normalized
        for term in (
            "lipstick",
            "lip balm",
            "lip gloss",
            "lip color",
            "lip colour",
        )
    ):
        return "Makeup", "lip product"

    for category, keywords in CATEGORY_RULES.items():
        for keyword in keywords:
            if keyword in normalized:
                return category, keyword

    return "Other", ""


def infer_category(text: str | None) -> str:
    """Return only the inferred product category label for a product title."""
    category, _ = classify_product(text)
    return category


def load_item_categories(
    items_path: Path = DEFAULT_ENRICHED_ITEMS_PATH,
    category_column: str = "inferred_category",
    include_other: bool = True,
) -> dict[int, str]:
    """Load an item_id -> category mapping from the enriched items Parquet file."""
    if not items_path.exists():
        raise FileNotFoundError(f"Items file not found: {items_path}")

    df = pl.read_parquet(items_path)

    required_columns = {"item_id", category_column}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {items_path}: {sorted(missing)}"
        )

    categories: dict[int, str] = {}
    for row in df.select(["item_id", category_column]).iter_rows(named=True):
        raw_category = row[category_column]
        if raw_category is None:
            continue
        category = str(raw_category).strip()
        if not category:
            continue
        if not include_other and category == "Other":
            continue
        categories[int(row["item_id"])] = category

    return categories
