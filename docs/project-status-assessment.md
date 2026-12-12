# ShopWise Recommender — Repository Status Assessment & Implementation Plan

**Assessment Date:** 2026-12-12  
**Repository:** `shopwise-recommender` (`https://github.com/sakshitanwar25/shopwise-recommender.git`)  
**Current Branch:** `main` (at `d76ab01`, synchronized with `origin/main`, with uncommitted Phase 3 work in the working tree)

---

## 1. Executive Summary

The repository has completed **Phase 1 (Data Engineering & Evaluation Setup)**, **Phase 2 (Evaluation Framework & Popularity Baseline)**, and **Steps 1–7 of Phase 3 (Metadata Enrichment, Content-Based V2 Embeddings, Hybrid Recommender, Cold-Start Evaluation, and Product Category Audit/Manual Review)**.

All **53 existing pytest unit/data tests** and **ruff lint checks** pass. However, a substantial body of Phase 3 code, evaluation scripts, tests, and reports is currently **untracked/uncommitted** in the working tree, one committed file (`sql/001_create_schema.sql`) has an accidental syntax-breaking typo (`);z`), and the category-aware fallback personalization work started in the category audit (`reports/phase-3/product_category_audit.csv` and `reports/phase-3/category_manual_review.csv`) has not yet been integrated into the item catalog or `HybridRecommender`.

**Phase 3 Step 8** is to **refine and integrate product category classification into the catalog and `HybridRecommender` (category-aware / improved fallback personalization), close the remaining Phase 3 engineering/testing/documentation gaps, and commit the stabilized Phase 3 baseline** before advancing to Phase 4 (Collaborative Filtering / Two-Stage Candidate Generation & Ranking) and Phase 5 (FastAPI Serving & Dockerized Deployment).

---

## 2. Git Branch & Working-Tree Status

- **Branch:** `main` (up to date with `origin/main`)
- **Latest Commit:** `d76ab01` — `feat: implement popularity baseline recommender`

### Modified (Unstaged) Files
| File | Observed Change | Assessment |
|---|---|---|
| `pyproject.toml` | Added `"sentence-transformers>=6.0.1"` | Needed for Phase 3 embedding generation (`src/features/item_embeddings.py`). |
| `uv.lock` | Updated dependency lockfile | Reflects `sentence-transformers` and transitive packages. |
| `src/evaluation/evaluator.py` | Added `BatchRecommender` support and `train_history_rows` | Enables fast vectorized batch evaluation for Content-Based V2 and Hybrid models. |
| `notebooks/01_data_exploration.ipynb` | Modified notebook state | Exploratory notebook changes. |
| `sql/001_create_schema.sql` | Changed `);` to `);z` on line 67 | **Bug:** Stray `z` causes SQL syntax failure. Must be reverted. |

### Untracked Files (Phase 3 Work-in-Progress)
- **Source modules:**
  - `src/features/__init__.py`
  - `src/features/item_embeddings.py`
  - `src/recommenders/content_based.py`
  - `src/recommenders/hybrid.py`
- **Scripts:**
  - `scripts/inspect_product_metadata.py`
  - `scripts/enrich_items.py`
  - `scripts/diagnose_content_based.py`
  - `scripts/audit_content_recommendations.py`
  - `scripts/evaluate_content_based.py`
  - `scripts/evaluate_hybrid.py`
  - `scripts/audit_hybrid_recommendations.py`
  - `scripts/evaluate_cold_start.py`
  - `scripts/audit_product_categories.py`
  - `scripts/create_category_review_sample.py`
- **Tests:**
  - `tests/test_content_based.py`
  - `tests/test_hybrid.py`
- **Reports (`reports/phase-3/`):**
  - `content_based_v2_metrics.csv`
  - `hybrid_metrics.csv`
  - `hybrid_quality_audit.md`
  - `cold_start_evaluation.csv`
  - `product_category_audit.csv`
  - `category_manual_review.csv`

---

## 3. Repository Structure & Configuration Audit

### Project Layout
- `config/pipeline.yaml` — 2/2 k-core thresholds (`min_user_interactions: 2`, `min_item_interactions: 2`), processed & filtered paths.
- `infra/docker-compose.yaml` — PostgreSQL 16 service (`shopwise-postgres`) mounting `../sql:/docker-entrypoint-initdb.d`.
- `sql/` — `001_create_schema.sql` (`categories`, `users`, `items`, `interaction_events`) and `002_create_indexes.sql`.
- `src/` — `config.py`, `data/` (`cleaning.py`, `loaders.py`, `transformations.py`, `validation.py`), `database/` (`connection.py`, empty `models.py`, empty `migrations/`), `evaluation/` (`metrics.py`, `evaluator.py`), `features/` (`item_embeddings.py`), `recommenders/` (`popularity.py`, `content_based.py`, `hybrid.py`, empty `__init__.py`), `utils/` (empty `constants.py`, `logging.py`).
- `scripts/` — 23 scripts spanning ingestion, PostgreSQL loading, profiling, splitting, enrichment, auditing, and evaluation.
- `tests/` — 7 test files (6 active with 53 tests; `tests/test_cleaning.py` is empty).
- `docs/` — Phase 0–2 documentation (`data-card.md`, `data-schema.md`, `er-diagram.md`, `filtering-profile.md`, `phase-1-eda-summary.md`, `phase-2-baselines.md`, `phase-2-readiness.md`, `popularity-baseline.md`, `split-report.md`, `plots/*.png`), empty `phase-0-decisions.md`, empty `adr/`.
- `reports/phase-3/` — 6 Phase 3 evaluation & audit artifacts.
- Root anomaly: 0-byte `uv` file committed in `e3902da`.

### `pyproject.toml` & `README.md`
- **`pyproject.toml`:** Targets Python `>=3.12`, managed with `uv` and `hatchling` (`packages = ["src"]`). Core runtime libraries: `polars`, `pyarrow`, `duckdb`, `pandas`, `datasets`, `psycopg[binary]`, `sqlalchemy`, `pydantic`, `pydantic-settings`, `python-dotenv`, `pyyaml`, `sentence-transformers`, `matplotlib`, `seaborn`. Dev tools: `pytest`, `ruff`. No collaborative filtering (`implicit`, `scipy`, `lightgbm`) or serving (`fastapi`, `uvicorn`) dependencies are declared yet.
- **`README.md`:** Only reflects Phase 1 completion and still lists `Popularity baseline`, `Offline Top-K evaluation`, `Collaborative filtering baseline`, `Candidate generation`, `Ranking model`, `FastAPI serving`, `Dockerized inference`, and `Monitoring and deployment` under Upcoming.

---

## 4. Data Inventory & Schemas

Dataset: **Amazon Reviews 2023 (`All_Beauty`)** from McAuley Lab.

| Layer / File | Size | Rows | Schema Summary |
|---|---:|---:|---|
| `data/raw/all_beauty_reviews.parquet` | 132.65 MB | 701,528 | 10 cols: `rating (Float64)`, `title (String)`, `text (String)`, `images (List[Struct])`, `asin`, `parent_asin`, `user_id`, `timestamp (Int64)`, `helpful_vote (Int64)`, `verified_purchase (Boolean)` |
| `data/raw/meta_All_Beauty.jsonl.gz` | 38.02 MB | — | Raw Amazon item metadata JSONL (gzipped) |
| `data/raw/sample_reviews.jsonl` | 5.56 MB | 10,000 | Sample JSONL used by `notebooks/01_data_exploration.ipynb` |
| `data/interim/clean_reviews.parquet` | 74.79 MB | 694,253 | Legacy clean artifact from `scripts/clean_data.py` (`event_datetime: Datetime(us, None)`) |
| `data/interim/raw_clean.parquet` | 71.55 MB | 694,252 | Canonical clean artifact from `scripts/ingest_data.py` (`event_ts: Datetime(us, UTC)`, `event_type`) |
| `data/processed/users.parquet` | 14.78 MB | 631,986 | `user_id (Int64)`, `source_user_id (String)` (SHA-256 deterministic positive BIGINT) |
| `data/processed/items.parquet` | 2.48 MB | 112,565 | `item_id (Int64)`, `source_item_id (String)`, `title (String)` |
| `data/processed/interactions.parquet` | 55.16 MB | 694,252 | `user_id`, `item_id`, `event_type`, `rating`, `review_text`, `event_ts (UTC)`, `helpful_vote`, `verified_purchase` |
| `data/processed/train_interactions.parquet` | 38.94 MB | 485,976 | Earliest 70% (`2000-11-01` to `2020-12-06 UTC`), 8 cols |
| `data/processed/validation_interactions.parquet` | 7.81 MB | 104,138 | Next 15% (`2020-12-06` to `2021-09-02 UTC`), 8 cols |
| `data/processed/test_interactions.parquet` | 8.40 MB | 104,138 | Final 15% (`2021-09-02` to `2023-09-09 UTC`), 8 cols |
| `data/processed/{train,validation,test}.parquet` | 74.78 MB total | 694,253 total | Legacy 11-col split files (`event_datetime`, 104,139 rows in `test.parquet`) |
| `data/processed/filtered/{users,items,interactions}.parquet` | 7.36 MB total | 22,883 / 12,133 / 57,717 | Iterative 2/2 k-core filtered tables |
| `data/processed/enriched_items.parquet` | 16.46 MB | 112,565 | 11 cols: `items` joined with `meta_All_Beauty.jsonl.gz` (`product_title`, `product_description`, `product_features`, `main_category`, `product_details`, `price`, `average_rating`, `rating_number`) |
| `data/processed/item_embeddings.parquet` | 135.67 MB | 112,565 | `item_id`, `source_item_id`, `embedding_0..383 (Float32)`, unit L2-norm (V1) |
| `data/processed/item_embeddings_v2.parquet` | 152.50 MB | 112,565 | `item_id`, `source_item_id`, `embedding_0..383 (Float32)`, unit L2-norm, all finite (V2 from enriched metadata) |

### Enriched Metadata Field Coverage (`enriched_items.parquet`, 112,565 items)
- `title`: 112,565 (100.00% non-empty)
- `product_title`: 112,553 (99.99% non-empty)
- `main_category`: 112,565 (100.00% non-empty) — broad Amazon store category, not granular beauty taxonomy
- `product_details`: 108,054 (95.99% non-empty)
- `product_description`: 19,160 (17.02% non-empty)
- `product_features`: 17,375 (15.44% non-empty)
- `price`: 17,702 non-null (15.73%)
- `average_rating` / `rating_number`: 112,565 non-null (100.00%)

---

## 5. Current Recommendation Models & Evaluation Framework

### Models Implemented
1. **`PopularityRecommender`** (`src/recommenders/popularity.py`)
   - Time-decayed (`decay_rate=0.001`), event-weighted (`view=1.0`, `like/save=3.0`, `cart=5.0`, `purchase=8.0`, `review=8.0` when `rating >= 4` else `0.0`) popularity ranking.
   - Supports optional `item_categories` in `fit()` and `context={"category": ...}` in `recommend()`.
   - Excludes seen items via `history`.
2. **`ContentBasedRecommender`** (`src/recommenders/content_based.py`)
   - Loads `data/processed/item_embeddings_v2.parquet` (384-dim `all-MiniLM-L6-v2` embeddings).
   - Builds an L2-normalized, recency-weighted (`exp(-decay_rate * age_days)`, `decay_rate=0.001`) and rating-weighted (`>=4 -> 2.0`, `>=3 -> 0.5`, `<3 -> 0.0`, `None -> 1.0`) user profile vector from training interactions.
   - Scores candidates by dot product (`profile @ embeddings.T`), excludes seen items, and supports both `recommend()` and chunked `recommend_batch(batch_size=64)`.
3. **`HybridRecommender`** (`src/recommenders/hybrid.py`)
   - Implements `recommend_batch()` combining `ContentBasedRecommender` with `PopularityRecommender` fallback.
   - Deduplicates, excludes seen items, and fills remaining slots up to `k` from global popularity when content produces `< k` items or no usable profile.

### Evaluation Framework
- **`src/evaluation/metrics.py`:** `precision_at_k`, `recall_at_k`, `ndcg_at_k` (binary & graded), `map_at_k`, `mrr`, `hit_rate_at_k`.
- **`src/evaluation/evaluator.py`:** `evaluate_recommender(interactions, recommender, k=10, evaluation_split="validation", batch_recommender=None)` evaluates users present in both `train` and `evaluation_split` (warm-start users: **6,181** in validation, **4,920** in test).

---

## 6. Existing Evaluation Results & Audits

### Quantitative Offline Evaluation (`K = 10`)

| Model | Split | Users Evaluated | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR | HitRate@10 | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Popularity Baseline | Validation | 6,181 | 0.000841 | 0.007981 | 0.003638 | 0.002307 | 0.002497 | 0.008413 | `docs/popularity-baseline.md` |
| Popularity Baseline | Test | 4,920 | *Not recorded* | *Not recorded* | *Not recorded* | *Not recorded* | *Not recorded* | *Not recorded* | `scripts/evaluate_popularity.py` (no CSV output; slow O(N) scan) |
| Content-Based V2 | Validation | 6,181 | 0.001537 | 0.012787 | 0.008735 | 0.007128 | 0.008278 | 0.015046 | `reports/phase-3/content_based_v2_metrics.csv` |
| Content-Based V2 | Test | 4,920 | 0.000854 | 0.007805 | 0.005893 | 0.005188 | 0.005452 | 0.008130 | `reports/phase-3/content_based_v2_metrics.csv` |
| Hybrid (Content V2 + Pop) | Validation | 6,181 | **0.001747** | **0.014809** | **0.009813** | **0.007919** | **0.009083** | **0.017149** | `reports/phase-3/hybrid_metrics.csv` |
| Hybrid (Content V2 + Pop) | Test | 4,920 | **0.000935** | **0.008618** | **0.006404** | **0.005601** | **0.005866** | **0.008943** | `reports/phase-3/hybrid_metrics.csv` |

- On **Validation**, Hybrid outperforms Content-Based V2 by **+13.7% Precision@10**, **+15.8% Recall@10**, **+12.4% NDCG@10**, and outperforms Popularity by **+107.7% Precision@10** and **+169.7% NDCG@10**.
- On **Test**, Hybrid improves over Content-Based V2 across all 6 metrics (**+9.5% Precision@10**, **+10.4% Recall@10**, **+8.7% NDCG@10**).

### Qualitative, Cold-Start & Category Audits (`reports/phase-3/`)
1. **Hybrid Quality Audit (`hybrid_quality_audit.md`):**
   - Of 6,181 eligible validation users, **5,236** have usable content profiles and **945 (15.3%)** fall back to popularity (all training ratings `< 3`).
   - All 5 sampled users (3 content, 2 popularity) received 10 unique recommendations with 0 seen-item overlaps and 0 duplicates.
   - Limitations noted in report: global (non-personalized) popularity fallback; audit script duplicated hybrid logic instead of calling `HybridRecommender`.
2. **True Cold-Start Evaluation (`cold_start_evaluation.csv`):**
   - 100 synthetic zero-history users: `100/100` received 10 valid catalog items, `0` duplicates, `0` invalid IDs.
   - However, `unique_recommendation_lists = 1`, `users_with_identical_list = 100`, and `catalogue_coverage = 0.0089%` (`10 / 112,565`), confirming identical global lists for all cold-start users.
3. **Product Category Audit & Manual Review (`product_category_audit.csv`, `category_manual_review.csv`):**
   - Rule-based classification across `112,565` items:
     - `Other`: 47,321 (42.04%)
     - `Hair Care & Styling`: 33,125 (29.43%)
     - `Nail Care`: 8,007 (7.11%)
     - `Eye Makeup`: 7,387 (6.56%)
     - `Makeup`: 6,310 (5.61%)
     - `Skin Care`: 4,178 (3.71%)
     - `Fragrance & Deodorants`: 3,989 (3.54%)
     - `Beauty Tools & Accessories`: 1,275 (1.13%)
     - `Hair Removal`: 846 (0.75%)
     - `Personal Care`: 127 (0.11%)
   - **Manual review (`category_manual_review.csv`):** 100 sampled items (10 per bucket) reviewed with **93/100 agreement** and **7 disagreements**:
     - `Hair Removal -> Other` (nose/ear hair trimmer)
     - `Makeup -> Beauty Tools & Accessories` (3D bracket lipstick protector)
     - `Other -> Skin Care` (foot peel mask)
     - `Other -> Nail Care` (nail color)
     - `Other -> Personal Care` (makeup removing wipes)
     - `Skin Care -> Beauty Tools & Accessories` (gua sha/serum gift set; travel spray bottles)

---

## 7. Verification Status (Tests & Linting)

- **`uv run pytest -v`:** **53 passed** in 18.58s (`test_content_based.py`: 5, `test_hybrid.py`: 10, `test_metrics.py`: 16, `test_popularity.py`: 6, `test_splits.py`: 6, `test_validation.py`: 10).
- **`uv run ruff check src tests scripts`:** **All checks passed!**

---

## 8. Completed vs. Incomplete Components

### Completed
- **Phase 1:** Environment & Docker/Postgres setup, raw data ingestion, SHA-256 deterministic IDs, cleaning & deduplication, data validation & referential integrity tests, k-core (2/2) filtering profiling, chronological 70/15/15 temporal splitting (`*_interactions.parquet`) and split tests, Phase 1 documentation & plots.
- **Phase 2:** Offline Top-K evaluation metrics (`metrics.py`) and evaluator (`evaluator.py`), time-decayed weighted `PopularityRecommender`, popularity tests and validation benchmark.
- **Phase 3 (Steps 1–7):** Product metadata matching & enrichment (`enriched_items.parquet`), `all-MiniLM-L6-v2` semantic embeddings (`item_embeddings_v2.parquet`), `ContentBasedRecommender` + batch inference + unit tests, `HybridRecommender` (`recommend_batch`) + unit tests, offline validation/test benchmarks (`content_based_v2_metrics.csv`, `hybrid_metrics.csv`), hybrid quality audit, true cold-start functional evaluation, and initial rule-based category audit + 100-item manual review.

### Incomplete
1. **Phase 3 Step 8 (Current Stopping Point):**
   - Refining the rule-based/semantic category classifier using the 7 manual review corrections and expanding coverage beyond 57.96% (47,321 items still `Other`).
   - Persisting `inferred_category` (or `item_categories`) into a clean catalog artifact (`enriched_items.parquet` or dedicated category mapping) and integrating category-aware / improved fallback personalization into `HybridRecommender`.
   - Adding single-user `HybridRecommender.recommend()` (and aligning `ContentBasedRecommender` fallback behavior so single-user and batch modes behave consistently).
   - Refactoring `scripts/audit_hybrid_recommendations.py` to invoke `HybridRecommender` directly rather than duplicating hybrid logic.
   - Fixing `sql/001_create_schema.sql` (`);z`), fixing `category_manual_review.csv` mixed delimiters, and documenting/committing Phase 3.
2. **Phase 4 (Modeling & Ranking Progression):**
   - Collaborative filtering baseline (e.g., implicit matrix factorization / ALS / item-KNN on train-only interactions or 2/2 filtered train subset).
   - Two-stage candidate generation (multi-source retrieval: CF + Content-Based + Popularity/Category) and learned ranking model (e.g., LightGBM / feature-engineered ranker using user-item affinity, popularity, recency, price, rating, category match).
   - Full evaluation comparison including latency, popularity bias/coverage, and warm vs. cold-start segment reporting.
3. **Phase 5 (Serving & Productionization):**
   - FastAPI inference service, Pydantic request/response schemas, artifact loading & health checks, Dockerfile/compose integration, latency benchmarking, and monitoring.

---

## 9. Potential Technical Problems & Risks

1. **SQL Schema Syntax Error (`sql/001_create_schema.sql:67`):** Trailing `z` (`);z`) in unstaged diff will fail PostgreSQL initialization.
2. **`PopularityRecommender.recommend()` Performance Bottleneck (`src/recommenders/popularity.py:129-133`):** Scans the entire `self._ranking` list (~78K items) via list comprehension before slicing `[:k]`. Over 11,101 validation+test users in `scripts/evaluate_popularity.py`, this performs ~870M Python loop iterations and stalls. Fix: collect at most `k` unseen items with early termination (`break`).
3. **`HybridRecommender` Missing `recommend()` & Duplicated Audit Logic:** `HybridRecommender` only implements `recommend_batch()`. `scripts/audit_hybrid_recommendations.py` re-implements hybrid logic locally (and passes `k=K` rather than `k - len(recs)` to popularity).
4. **Inconsistent Fallback in `ContentBasedRecommender.recommend()` vs `recommend_batch()`:** Single-user `recommend()` returns `self.item_ids[:k]` (arbitrary catalog order) when history is empty or `profile is None`, whereas `recommend_batch()` omits the user so `HybridRecommender` can apply popularity fallback.
5. **`category_manual_review.csv` Delimiter Corruption & Low Category Coverage:** Line 1 mixes commas and tabs (`item_id,\tproduct_title,...\t\t...`) while lines 2–101 are tab-delimited; `42.04%` of catalog items are `Other` and `audit_product_categories.py` inspects only `product_title` (ignoring `product_features`, `product_description`, `product_details`).
6. **Zero-Diversity Cold-Start Fallback:** All 100 synthetic cold-start users and all 945 low-rating validation users receive the exact same top-10 popular items (`0.0089%` catalog coverage).
7. **Warm-Start-Only Evaluator & Unused `recommender` Arg in Batch Mode (`src/evaluation/evaluator.py`):** Users with no training history (most of validation/test splits) are skipped; when `batch_recommender` is supplied, callers still have to pass a dummy `recommender` callable (`lambda user_id, history, k: []`). Also, `evaluate_popularity.py` has no saved CSV report for test-split comparison.
8. **Dual Phase-1 Pipeline Artifacts:** `data/interim/clean_reviews.parquet` (694,253 rows) and `data/processed/{train,validation,test}.parquet` (694,253 total rows, tested by `scripts/validate_splits.py`) coexist with `raw_clean.parquet` (694,252 rows) and `{train,validation,test}_interactions.parquet` (694,252 total rows, tested by `tests/test_splits.py`).
9. **Empty Stubs & Working-Tree Hygiene:** Empty files (`tests/test_cleaning.py`, `src/database/models.py`, `src/utils/constants.py`, `src/utils/logging.py`, root `uv`) and 21 uncommitted modified/untracked items on `main`.

---

## 10. Proposed Implementation Plan (Starting at Phase 3 Step 8)

### Phase 3 Step 8 — Category Refinement, Personalized Fallback & Phase 3 Completion
1. **Hotfix Immediate Hygiene Issues:**
   - Revert stray `z` in `sql/001_create_schema.sql`.
   - Optimize `PopularityRecommender.recommend()` to terminate early after collecting `k` unseen items (add regression/benchmark test and generate complete validation + test metrics for popularity baseline).
   - Normalize `reports/phase-3/category_manual_review.csv` formatting if kept as a review artifact.
2. **Refine & Persist Product Category Classification:**
   - Incorporate the 7 manual review corrections (e.g., excluding grooming trimmers from `Hair Removal`, mapping `mask bracket`/`lipstick protector`/`gua sha` sets/`spray bottles` to `Beauty Tools & Accessories`, adding `foot peel mask`, `nail color`, `makeup removing wipes` rules).
   - Leverage `product_features`, `product_description`, and `product_details` (or zero-shot/embedding nearest-prototype classification on `item_embeddings_v2.parquet` for remaining `Other` beauty items) to raise classified coverage cleanly while keeping true non-beauty items in `Other`.
   - Persist `inferred_category` into `data/processed/enriched_items.parquet` (or `data/processed/item_categories.parquet`) with automated validation tests.
3. **Upgrade `HybridRecommender` (Category-Aware & Single-User Support):**
   - Pass `item_categories` to `PopularityRecommender.fit(...)`.
   - Infer user preferred category (e.g., from positive or recent interaction history, or context `{"category": ...}`) for fallback when `ContentBasedRecommender` returns fewer than `k` items or has no positive profile; gracefully fall back to global popularity when category is `None` or `"Other"` or exhausted.
   - Implement `HybridRecommender.recommend(user_id, k, context, history)` sharing the same core selection/fallback logic as `recommend_batch()`.
   - Update `scripts/audit_hybrid_recommendations.py` to call `HybridRecommender` directly.
4. **Re-Evaluate, Test & Document Phase 3:**
   - Add unit tests for category-aware fallback, `HybridRecommender.recommend()`, and category classification rules.
   - Re-run `evaluate_popularity.py`, `evaluate_hybrid.py`, `evaluate_cold_start.py`, `audit_hybrid_recommendations.py`, `pytest`, and `ruff`.
   - Write `docs/phase-3-content-hybrid.md`, update `README.md` status checklist, and commit Phase 3 cleanly.

### Phase 4 — Collaborative Filtering, Candidate Generation & Ranking
1. **Collaborative Filtering Baseline:** Implement item-KNN and/or implicit ALS (`implicit`) trained strictly on `train_interactions.parquet` (and compare full vs. 2/2 train-filtered eligibility), evaluated on the shared `evaluator.py` framework.
2. **Two-Stage Architecture (Retrieval + Ranking):**
   - Stage 1 Candidate Generation: Union/blending of Content-Based V2 ANN/dot-product candidates, Collaborative Filtering candidates, and Popularity/Category-Popularity candidates.
   - Stage 2 Feature Engineering & Ranking: Build pairwise user-item features (CF score, content similarity, item time-decayed popularity, price, average rating, rating count, category match, user activity stats) and train a ranker (e.g., LightGBM LambdaRank/binary) with strict temporal leakage prevention.
3. **Extended Evaluation:** Add warm vs. cold-start segmented evaluation, catalog coverage, novelty/popularity bias, and latency benchmarks.

### Phase 5 — Production Serving & Deployment
1. **Serving Layer:** Build FastAPI service (`src/api/`) with `/health` and `/recommend` endpoints, Pydantic schemas, preloaded embedding/index/popularity artifacts, and graceful cold-start/category-context handling.
2. **Containerization & Quality Gates:** Add `Dockerfile`, extend `infra/docker-compose.yaml` (API + PostgreSQL), add API integration tests, latency benchmarks, and monitoring/logging via `src/utils/logging.py`.
