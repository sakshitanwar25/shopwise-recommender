# Product Taxonomy & Category Classification

## 1. Motivation

The raw Amazon `All_Beauty` metadata (`data/raw/meta_All_Beauty.jsonl.gz`) provides a coarse `main_category` field that does not separate granular beauty subcategories (such as hair care, skin care, nail care, or fragrance). Granular categories are needed to support:

- Category-aware popularity recommendations for cold-start and browsing users.
- Category-scoped fallback inside `HybridRecommender`.
- Catalog diagnostics and diversity analysis.

---

## 2. Category Taxonomy

Products in `data/processed/enriched_items.parquet` are assigned a single `inferred_category` across nine beauty categories plus an `Other` catch-all bucket:

1. `Hair Removal`
2. `Beauty Tools & Accessories`
3. `Nail Care`
4. `Eye Makeup`
5. `Hair Care & Styling`
6. `Skin Care`
7. `Makeup`
8. `Fragrance & Deodorants`
9. `Personal Care`
10. `Other`

---

## 3. Classification Methodology

Category assignment is implemented in [`src/features/categories.py`](../src/features/categories.py) (`classify_product`, `infer_category`, `load_item_categories`).

### Design Rules
- **Title-only matching:** Classification inspects `product_title` only. Descriptions and `product_details` are intentionally excluded because boilerplate, cross-selling copy, and compatibility lists introduce false positives.
- **Exclusion guard (`EXCLUSIONS`):** Non-beauty items or misleading keyword matches (e.g., camera lenses, face shields, soap/candle making supplies, pet grooming, nose/ear hair trimmers) are routed to `Other` before category rules run.
- **Targeted overrides:** Specific multi-word overrides handle mixed-signal titles (e.g., `lipstick protection stand`, `travel spray bottle`, `refillable travel container` → `Beauty Tools & Accessories`; `makeup brush set` and lip products → `Makeup`).
- **Ordered rule matching:** Remaining titles are matched in priority order across `CATEGORY_RULES`; unmatched or empty titles default to `Other`.

---

## 4. Persisted Catalog Distribution

`inferred_category` was persisted into `data/processed/enriched_items.parquet` via [`scripts/add_item_categories.py`](../scripts/add_item_categories.py) (and integrated into [`scripts/enrich_items.py`](../scripts/enrich_items.py)) using stable `item_id` joins while preserving all 11 existing metadata columns.

- **Total items:** `112,565`
- **Unique `item_id`s:** `112,565`
- **Missing / null labels:** `0`
- **Classified beauty items (non-`Other`):** `65,643` (`58.32%`)
- **Unclassified / non-beauty (`Other`):** `46,922` (`41.68%`)

| `inferred_category` | Items | Share |
|---|---:|---:|
| `Other` | 46,922 | 41.68% |
| `Hair Care & Styling` | 33,088 | 29.39% |
| `Nail Care` | 8,112 | 7.21% |
| `Eye Makeup` | 7,387 | 6.56% |
| `Makeup` | 6,235 | 5.54% |
| `Skin Care` | 4,241 | 3.77% |
| `Fragrance & Deodorants` | 3,968 | 3.53% |
| `Beauty Tools & Accessories` | 1,525 | 1.35% |
| `Hair Removal` | 824 | 0.73% |
| `Personal Care` | 263 | 0.23% |

---

## 5. Validation & Limitations

- See [`reports/phase-3/category_validation_report.md`](../reports/phase-3/category_validation_report.md) for the 100-item manual validation against `human_category` (`93.0%` baseline agreement, `95.6%` non-`Other` baseline precision, and `100/100` in-sample agreement after justified rule refinements).
- **Limitations:**
  - `41.68%` of items remain in `Other` (a mix of non-beauty products in the raw `All_Beauty` dump and beauty products whose titles omit explicit category keywords).
  - Single-label classification forces multi-category bundles/kits into the highest-priority category.
  - Because refinements were evaluated on the same 100-item sample used to inspect the 7 baseline disagreements, an independent held-out sample is required to establish an unbiased post-refinement precision estimate.
