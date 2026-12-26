# ShopWise Recommender

Production-oriented personalized recommendation engine built from real-world Amazon review data.

The project demonstrates an end-to-end recommendation system workflow covering data engineering, validation, temporal evaluation, recommendation baselines, candidate generation, ranking, API serving, and deployment.

---

## Project Status

### Phase 1 — Data Engineering & Evaluation Setup

**Status: Complete**

Completed:

- [x] Project structure and environment
- [x] Raw dataset download
- [x] Data ingestion with Polars
- [x] Data cleaning and deduplication
- [x] PostgreSQL schema
- [x] PostgreSQL bulk loading
- [x] Data validation
- [x] Interaction filtering analysis
- [x] 2/2 k-core candidate filtering analysis
- [x] Temporal 70/15/15 train/validation/test split
- [x] Automated validation tests
- [x] Phase 1 documentation

### Phase 2 — Evaluation Framework & Popularity Baseline

**Status: Complete**

- [x] Top-K ranking metrics (`Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, `MRR`, `HitRate@K`)
- [x] Temporal offline evaluator (`src/evaluation/evaluator.py`)
- [x] Time-decayed, event-weighted `PopularityRecommender` (`src/recommenders/popularity.py`)
- [x] Automated evaluation & recommender tests

### Phase 3 — Content-Based, Hybrid & Category-Aware Recommendations

**Status: Complete**

- [x] Product metadata enrichment (`data/processed/enriched_items.parquet`)
- [x] `all-MiniLM-L6-v2` item embeddings (`data/processed/item_embeddings_v2.parquet`)
- [x] `ContentBasedRecommender` with recency- and rating-weighted user profiles
- [x] `HybridRecommender` (single-user `recommend()` and `recommend_batch()`)
- [x] Validated product taxonomy (`inferred_category`) & category-aware popularity fallback
- [x] Offline validation/test evaluation, cold-start evaluation, and quality audits (`docs/phase-3-content-hybrid.md`, `docs/product-taxonomy.md`)

### Phase 4 — Collaborative Filtering

**Status: Complete**

- [x] Sparse interaction matrix engineering (`src/features/interaction_matrix.py`) with `binary`, `positive_only`, and `confidence_weighted` weighting
- [x] Sparse Top-N `ItemItemCFRecommender` (`src/recommenders/item_item_cf.py`, `docs/phase-4-item-item-cf.md`)
- [x] Query-time sparse User-User CF feasibility benchmark & evidence-based rejection (`docs/phase-4-user-user-cf.md`)
- [x] Hu-Koren-Volinsky Weighted Implicit ALS (`src/recommenders/implicit_mf.py`, `docs/phase-4-implicit-matrix-factorization.md`) & PyTorch CPU BPR feasibility benchmark (`reports/phase-4/bpr_feasibility.md`)
- [x] Validation tuning, unified validation/test evaluation, cold-start integration, and automated unit/numerical tests (`docs/phase-4-collaborative-filtering.md`)

### Phase 5 — Multi-Source Candidate Generation

**Status: Complete**

- [x] Modular `src/candidate_generation/` package integrating Popularity, Content-Based, Item-Item CF, and Implicit ALS generators with shared orchestrator and YAML/dict configuration (`docs/phase-5-architecture.md`)
- [x] Deduplication preserving full source attribution, raw source scores, and intra-source ranks (`src/candidate_generation/candidate_merger.py`)
- [x] Four fusion strategies (`rrf`, `minmax_weighted`, `rank_weighted`, `union`), configurable `isolate` / `fail_fast` failure policies, and explicit cold-start popularity fallback
- [x] Full validation evaluation across `K = 50, 100, 200, 500` (`CandidateRecall@500 = 0.106739`, `89.99%` catalog coverage), source overlap/ablation studies, segment analysis (`91,783` cold-start users), and latency benchmarks (`17.68 ms/user` batched) (`docs/phase-5-candidate-generation.md`)

### Phase 6 — Learning-to-Rank (LTR)

**Status: Complete**

- [x] Leakage-safe 40-feature extraction pipeline (`src/ranking/feature_extractor.py`, `src/ranking/feature_schema.py`) spanning candidate sources, strictly past user/item statistics, safe catalog metadata, and vectorized user-item affinities
- [x] Chronological internal train split (`train_base -> train_target`, `316` query groups) and untouched validation (`6,181` groups) & test (`4,920` groups) ranking datasets (`src/ranking/training_data.py`)
- [x] Unified comparison across `Phase5FusionRanker`, `PopularityBaselineRanker`, `WeightedLinearRanker` (`+23.64%` Test NDCG@10), `LogisticPointwiseRanker`, `HistGBDTRanker` (`+10.84%` Test NDCG@10, `+26.46%` MAP@10), and PyTorch ListNet/Pairwise `NeuralLTRRanker` (`docs/phase-6-learning-to-rank.md`)
- [x] End-to-end `RankedRecommendationEngine` integrating Phase 5 retrieval + Phase 6 ranking (`65.0 users/sec` batched, `6.14 ms/user` single-user Stage-2 overhead) with cold-start & error fallbacks (`docs/phase-6-ranking-architecture.md`)

### Phase 7 — Production Recommendation Serving API

**Status: Complete**

- [x] Modular FastAPI backend (`src/api/`) integrating Phase 5 candidate generation and Phase 6 ranking via `ModelService` lifespan loading and non-blocking `run_in_threadpool` execution (`docs/phase-7-api-architecture.md`)
- [x] Endpoints: `GET /health`, `GET /ready`, `GET /recommendations/{user_id}`, `POST /recommendations`, `POST /recommendations/batch`, `GET /products/{product_id}`, `GET /products/{product_id}/similar`, plus OpenAPI `/docs` and `/redoc` (`docs/phase-7-api-usage.md`)
- [x] Request validation, `400`/`404`/`422`/`503`/`504` structured error responses, `X-Request-ID` request logging, and cold-start fallback handling
- [x] Docker deployment configuration (`Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.env.example`), live smoke verification, API benchmarks (`reports/phase-7/api_performance_benchmark.md`), and automated API tests (`tests/api/`)

### Phase 8 — Low-Latency Serving Optimization & Observability

**Status: Complete**

- [x] Reproducible performance baseline & post-optimization profiling (`scripts/profile_recommendation_api.py`, `reports/phase-8/performance_baseline.{md,csv}`, `performance_optimized.{md,csv}`)
- [x] Modular `src/retrieval/` vector search supporting `ExactVectorIndex` and `FaissANNVectorIndex` (`IndexHNSWFlat` M=32 efConstruction=128 efSearch=128, `Recall@10 = 0.9940`, `P50 = 5.61 ms` standalone vs `31.50 ms` exact, `docs/phase-8-ann-retrieval.md`)
- [x] Zero-copy Phase 5/6 ANN integration (`ContentBasedRecommender.from_vector_index`) reducing single-user warm `GET /recommendations/{user_id}` uncached P50 from `493.73 ms` to `43.46 ms` (`11.4x` speedup) with `0.9997` Top-10 ranked overlap against exact retrieval (`reports/phase-8/ann_vs_exact_pipeline_comparison.md`)
- [x] Startup-validated read-only `ImplicitMFRecommender` active-factor caching reducing `source_implicit_als` P50 from `92.36 ms` to `7.84 ms` (`11.8x` speedup) and transient 10-request `tracemalloc` peak from `330.75 MB` to `1.54 MB` (`99.5%` reduction)
- [x] Bounded-cardinality Prometheus `/metrics`, configurable OpenTelemetry tracing (`src/observability/`), API security hardening (`src/api/security.py`), multi-concurrency load testing (`scripts/load_test_api.py`), and hardened Compose observability profile (`docs/phase-8-observability.md`, `docs/phase-8-security.md`, `docs/phase-8-deployment.md`)

Upcoming (Phase 9+):

- [ ] Cloud/container registry CI/CD deployment and drift monitoring

---

## Dataset

This project uses the **Amazon Reviews 2023** dataset from McAuley Lab.

**Category:** `All_Beauty`

The dataset contains user reviews, ratings, timestamps, helpfulness information, user identifiers, product identifiers, and review metadata.

The original dataset spans May 1996 to September 2023.

See [`docs/data-card.md`](docs/data-card.md) for dataset details, processing decisions, and limitations.

---

## Recommendation Objective

The goal is **personalized Top-K recommendation**, not simply rating prediction.

Given a user's historical interactions, the system will:

1. Generate candidate products.
2. Rank the candidates according to the user's preferences.
3. Return the Top-K products most likely to be relevant to the user.

The system will eventually evaluate:

- Candidate retrieval quality
- Ranking quality
- Precision@K
- Recall@K
- NDCG@K
- Popularity bias
- Cold-start behavior
- Inference latency
- Serving reliability

---

## Phase 1 Pipeline

```text
                Amazon Reviews
                       |
                       v
                Raw Parquet Data
                       |
                       v
              Ingestion + Cleaning
                       |
                       v
                Deduplication
                       |
                       v
             Stable User/Item IDs
                       |
              +--------+--------+
              |                 |
              v                 v
      Processed Parquet     PostgreSQL
              |                 |
              +--------+--------+
                       |
                       v
                 Data Validation
                       |
                       v
              Filtering Analysis
                       |
                       v
             Temporal Splitting
                       |
              +--------+--------+
              |        |        |
              v        v        v
            Train  Validation  Test