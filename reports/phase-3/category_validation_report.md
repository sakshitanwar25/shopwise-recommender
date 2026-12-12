# Category Validation Report — Phase 3

## 1. Objective

Validate the rule-based product category classifier against human-reviewed ground-truth labels (`human_category`) in `reports/phase-3/category_manual_review.csv`, inspect disagreements, apply justified rule refinements, and document precision and limitations.

---

## 2. Review Sample & Data Hygiene

- **Sample source:** `reports/phase-3/category_manual_review.csv` (`100` products stratified across all `10` predicted buckets, `10` per bucket, random seed `42`).
- **CSV delimiter fix:** The raw review file contained mixed comma+tab headers and 8 trailing empty tab columns per row. It was normalized to standard 6-column comma-delimited CSV (`item_id,product_title,inferred_category,matched_keyword,human_category,review_notes`) without modifying any `human_category` or `review_notes` values.

---

## 3. Baseline Validation Results (Pre-Refinement)

Evaluated across all `100` manually reviewed products using `human_category` as the reference:

- **Overall agreement:** `93 / 100` (`93.0%`)
- **Non-`Other` micro-precision:** `86 / 90` (`95.6%`)

| Category | Predicted | Human | True Positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `Beauty Tools & Accessories` | 10 | 13 | 10 | 100.0% | 76.9% |
| `Eye Makeup` | 10 | 10 | 10 | 100.0% | 100.0% |
| `Fragrance & Deodorants` | 10 | 10 | 10 | 100.0% | 100.0% |
| `Hair Care & Styling` | 10 | 10 | 10 | 100.0% | 100.0% |
| `Hair Removal` | 10 | 9 | 9 | 90.0% | 100.0% |
| `Makeup` | 10 | 9 | 9 | 90.0% | 100.0% |
| `Nail Care` | 10 | 11 | 10 | 100.0% | 90.9% |
| `Other` | 10 | 8 | 7 | 70.0% | 87.5% |
| `Personal Care` | 10 | 11 | 10 | 100.0% | 90.9% |
| `Skin Care` | 10 | 9 | 8 | 80.0% | 88.9% |

---

## 4. Inspection of the Seven Disagreements

1. **`6693597386493828833`** — *SUPRENT Nose and Ear Hair Trimmer ... Nose Hair Remover ...*
   - Predicted: `Hair Removal` (`hair remover`) → Human: `Other` (*"Appears outside the defined beauty-product categories."*)
   - Action: Added nose/ear hair trimmer terms (`nose and ear hair`, `nose hair trimmer`, `ear hair trimmer`, `nose hair remover`) to `EXCLUSIONS`.
2. **`8678921543973329996`** — *3D Bracket for Comfortable Cover Wearing ... Lipstick Protection Stand ...*
   - Predicted: `Makeup` (`lip product`) → Human: `Beauty Tools & Accessories` (*"Beauty tool, applicator, or accessory."*)
   - Action: Added `lipstick protection stand` and `lipstick protection` to `BEAUTY_TOOL_OVERRIDES`.
3. **`3521351702077903857`** — *Foot Peel Mask Exfoliating Baby Soft Feet Skin Peeling Booties ...*
   - Predicted: `Other` → Human: `Skin Care` (*"Skincare treatment or topical product."*)
   - Action: Added `foot peel mask`, `foot peel`, and `foot peeling` to `Skin Care`. (Note: generic `foot mask` was intentionally excluded because it caused a false positive on *MyFoot Moisturizing Foot Wipe for After Foot Mask Peel*.)
4. **`5684260389477382839`** — *WET N WILD COLOR ICON NAIL COLOR #BOW IN MY PRESENCE 33828*
   - Predicted: `Other` → Human: `Nail Care` (*"Nail-care or manicure product."*)
   - Action: Added `nail color` and `nail colour` to `Nail Care`.
5. **`3511873895830820204`** — *PURRO Pearl Patterned Soft Clean Towels ... Makeup Removing Wipes ...*
   - Predicted: `Other` → Human: `Personal Care` (*"Wipe or personal-care cleansing product."*)
   - Action: Added `makeup removing wipes`, `makeup remover wipes`, `cleansing wipes`, and `facial wipes` to `Personal Care`.
6. **`4537826120334471137`** — *Gua Sha Massage Tools & Rose Oil & Vitamin C Serum in One Set ...*
   - Predicted: `Skin Care` (`serum`) → Human: `Beauty Tools & Accessories` (*"Beauty tool, applicator, or accessory."*)
   - Action: Added `gua sha`, `gua sha tool`, and `gua sha massage` to `Beauty Tools & Accessories`.
7. **`1490302103696180449`** — *6 Pieces 2 Oz (60 ml) Travel Spray Bottles Refillable Travel Containers ...*
   - Predicted: `Skin Care` (`skincare`) → Human: `Beauty Tools & Accessories` (*"Beauty tool, applicator, or accessory."*)
   - Action: Added `travel spray bottle`, `fine mist spray bottle`, and `refillable travel container` to `BEAUTY_TOOL_OVERRIDES`.

---

## 5. Post-Refinement Verification & Catalog Impact

- **In-sample manual review agreement:** `100 / 100` (all 7 disagreements resolved with `0` regressions on the original 93 agreements).
- **Catalog coverage (`112,565` items):**
  - Before refinement: `65,244` classified (`57.96%`), `47,321` `Other` (`42.04%`).
  - After refinement: `65,643` classified (`58.32%`), `46,922` `Other` (`41.68%`).
  - Total items whose label changed: `636 / 112,565`.

---

## 6. Limitations

1. **In-sample bias on refined metrics:** The `100 / 100` agreement after refinement reflects verification on the same 100 items used to diagnose errors. A fresh, independent stratified sample is needed to measure unbiased out-of-sample precision.
2. **Sample size:** `10` items per predicted bucket provides directional per-category precision (`70%–100%` baseline) with wide confidence intervals.
3. **Title-only scope:** `41.68%` of items remain `Other`; descriptions and `product_details` were intentionally not used for keyword matching to avoid false positives.
4. **Bundle ambiguity:** Multi-item sets (e.g., serum + gua sha tool) can legitimately belong to multiple categories under a single-label schema.
