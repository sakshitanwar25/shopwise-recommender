# Cold-Start & Edge-Case Analysis — Phase 4 Collaborative Filtering

## 1. Overview

Collaborative filtering models (`ItemItemCFRecommender` and `ImplicitMFRecommender`) require positive training interactions (`rating >= 3.0`) to build item co-occurrences or user latent factors. Neither model can personalize recommendations for zero-history users, unknown items, or users with only negative (`< 3.0`) training ratings.

By design, standalone collaborative models return `[]` when no collaborative signal exists (rather than silently masquerading global popularity as CF), and integrate with an explicit `fallback_recommender` (`PopularityRecommender` or Phase 3 `HybridRecommender`) when full Top-K coverage is required.

---

## 2. Empirical Segment Coverage (`6,181` Warm Validation Users, `K = 10`)

Measured on the trained `data/models/item_item_cf` and `data/models/implicit_als` artifacts:

| User Segment (`pos_deg`) | Users (`6,181`) | `ItemItemCF` Rec Cov | `ItemItemCF` `% < 10` Recs | `ImplicitALS` Rec Cov | `ImplicitALS` `% < 10` Recs | `ImplicitALS + Pop Fallback` Rec Cov |
|---|---:|---:|---:|---:|---:|---:|
| `pos_deg = 0` (negative-only `< 3.0`) | 945 | 0.00% | 100.00% | 0.00% | 100.00% | **100.00%** |
| `pos_deg = 1` | 3,955 | 63.08% | 77.70% | **100.00%** | **0.00%** | **100.00%** |
| `pos_deg = 2..5` | 1,072 | 89.55% | 42.54% | **100.00%** | **0.00%** | **100.00%** |
| `pos_deg > 5` | 209 | 100.00% | 0.00% | **100.00%** | **0.00%** | **100.00%** |

- **True cold-start (`100` synthetic zero-history users `-1..-100`):**
  - `ItemItemCF` standalone: `0 / 100`
  - `ImplicitALS` standalone: `0 / 100`
  - `ImplicitALS + Popularity fallback`: **`100 / 100`** receive `10` valid catalog items.
- **Temporal split cold-start scale:**
  - Validation split: `91,783 / 97,964` users (`93.69%`) had zero training interactions.
  - Test split: `93,244 / 98,164` users (`94.99%`) had zero training interactions.

---

## 3. Edge-Case Behavior & Verification

Verified programmatically in [`tests/test_collaborative_evaluation.py`](../../tests/test_collaborative_evaluation.py):

| Edge Case | Standalone `ItemItemCF` / `ImplicitALS` | With `fallback_recommender` (`Popularity` / `Hybrid`) |
|---|---|---|
| New user with zero history (`[]`) | Returns `[]` (honest no-CF behavior) | Falls back to `Popularity` / `Hybrid` Top-K |
| User with only negative ratings (`< 3.0`) | `deg=0` factor (`0` vector) → returns `[]` | Falls back while excluding disliked seen items |
| User with 1 positive interaction | `ItemItemCF`: 63.1% get `>=1` neighbor; `ImplicitALS`: 100% get Top-K | Missing slots filled without duplicates |
| User with multiple / heavy interactions | Full CF ranking excluding all seen items | Top-K filled without invoking fallback |
| Unknown user ID (`history=None` or `[]`) | Returns `[]` | Falls back safely |
| Unknown product ID in history | Ignored in scoring; still excluded from outputs | Content/Popularity fallback handles unseen items |
| Isolated / inactive product (`deg=0`) | `similar_items` returns `[]`; zero factor vector | Safely skipped from ALS recommendations |
| No eligible unseen candidates | Returns `[]` | Returns unseen fallback items if any exist |
| Duplicate items in history | Deduplicated and excluded from candidates | Deduplicated and excluded |
| `K <= 0` | Raises `ValueError("k must be greater than 0")` | Raises `ValueError` |
| Non-finite factors or similarities | `ImplicitMFRecommender` raises `FloatingPointError`; `ItemItemCF` filters NaN/Inf | Guarded before ranking |

---

## 4. Fallback Strategy Recommendations

- For **production / Phase 5 serving**, use **Content-Based V2 + Category-Aware Popularity** (`HybridRecommender`) as the fallback behind collaborative filtering (`ImplicitALS` / `ItemItemCF`), because `ContentBasedRecommender` handles new/unseen items (`71.7%` of test items) while Category-Aware Popularity handles pure zero-history cold-start users.
