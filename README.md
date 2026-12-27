# ShopWise Recommender

End-to-end, production-oriented AI product recommendation platform built on the **Amazon Reviews 2023 (`All_Beauty`)** dataset — spanning data engineering, temporal evaluation, multi-source candidate generation, Learning-to-Rank, FAISS HNSW ANN retrieval, FastAPI serving, security & observability, Docker CI/CD, and a React + TypeScript storefront.

---

## 1. Problem Statement & Objective

Real-world e-commerce catalogs have tens of thousands of products and severe sparsity/cold-start challenges. The goal of **ShopWise** is **personalized Top-K recommendation** — not just rating prediction:

1. Retrieve relevant candidate items efficiently from multiple complementary signals.
2. Re-rank candidates with leakage-safe Learning-to-Rank features.
3. Serve low-latency Top-K recommendations, similar products, and catalog search through a hardened FastAPI API and modern web UI.

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["React + TS + Vite Frontend (frontend/)"] -->|"HTTPS / JSON"| GW["Nginx / Reverse Proxy (optional BFF X-API-Key)"]
    GW --> API["FastAPI Backend (src/api/)"]
    API --> SEC["SecurityMiddleware (Auth, Rate Limit, Body Cap, Headers)"]
    SEC --> SVC["RecommendationService + Bounded TTL Cache"]
    SVC --> CG["Phase 5 Multi-Source Orchestrator (RRF)"]
    CG --> POP["Popularity"]
    CG --> CB["Content-Based + FAISS HNSW"]
    CG --> CF["Item-Item CF"]
    CG --> ALS["Implicit ALS"]
    CG --> LTR["Phase 6 Feature Extractor (40) + LTR Ranker"]
    API -.-> PROM["Prometheus /metrics + alerts.yml"]
    API -.-> OTEL["OpenTelemetry OTLP HTTP"]
```

Detailed diagrams: [`docs/architecture/system-architecture.md`](docs/architecture/system-architecture.md).

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data & ML** | Python 3.13, Polars, Pandas, PyArrow, NumPy, SciPy, scikit-learn, PyTorch (CPU), `sentence-transformers` (`all-MiniLM-L6-v2`), PostgreSQL, DuckDB |
| **Retrieval & Ranking** | FAISS (`IndexHNSWFlat`), Item-Item Cosine CF, Implicit ALS, RRF Fusion, Weighted Linear / Logistic / HistGBDT / Neural LTR |
| **Backend API** | FastAPI, Pydantic v2, Pydantic Settings, Uvicorn, `uv` |
| **Frontend** | React 19, TypeScript (strict), Vite 6, Tailwind CSS v4, React Router v7, TanStack Query v5, Recharts, Lucide React, Vitest |
| **Ops & Observability** | Docker, Docker Compose, GitHub Actions CI/CD, GHCR, Prometheus + alert rules, OpenTelemetry |

---

## 4. Project Phases & Status

### Phase 1 — Data Engineering & Evaluation Setup (`Complete`)
- Raw dataset download (`All_Beauty`), Polars ingestion, cleaning, deduplication, stable integer IDs, PostgreSQL bulk loading, data validation, filtering analysis, and temporal **70/15/15 split** (`694,252` total interactions: `485,976` train, `104,138` validation, `104,138` test).

### Phase 2 — Evaluation Framework & Popularity Baseline (`Complete`)
- Top-K ranking metrics (`Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, `MRR`, `HitRate@K`), temporal evaluator (`src/evaluation/evaluator.py`), and time-decayed `PopularityRecommender` (`src/recommenders/popularity.py`).

### Phase 3 — Content-Based, Hybrid & Category-Aware (`Complete`)
- Enriched metadata (`112,565` items in `enriched_items.parquet`), `all-MiniLM-L6-v2` embeddings (`384`-d), `ContentBasedRecommender`, `HybridRecommender`, and validated `inferred_category` taxonomy (`docs/product-taxonomy.md`).

### Phase 4 — Collaborative Filtering (`Complete`)
- Sparse interaction matrices (`src/features/interaction_matrix.py`), `ItemItemCFRecommender`, User-User CF feasibility study (rejected based on evidence), and Hu-Koren-Volinsky Weighted `ImplicitMFRecommender`.

### Phase 5 — Multi-Source Candidate Generation (`Complete`)
- Modular `src/candidate_generation/` orchestrator integrating Popularity, Content-Based, Item-Item CF, and Implicit ALS with deduplication, source attribution, RRF/weighted fusion, failure isolation, and cold-start popularity fallback (`CandidateRecall@500 = 0.106739`, `89.99%` catalog coverage).

### Phase 6 — Learning-to-Rank (`Complete`)
- Leakage-safe 40-feature pipeline (`src/ranking/feature_extractor.py`) across candidate sources, strictly past user/item stats, safe metadata, and user-item affinities.
- Unified evaluation on `4,920` untouched test groups (`reports/phase-6/test_model_comparison.csv`):

| Model | Test NDCG@10 | Test MAP@10 | Test MRR@10 | Recall@10 | Catalog Coverage@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `weighted_linear` | **0.00716** | **0.00605** | **0.00629** | 0.01045 | **17.41%** |
| `hist_gbdt_ltr` | 0.00642 | 0.00520 | 0.00544 | 0.01007 | 4.08% |
| `phase5_fusion` | 0.00579 | 0.00411 | 0.00439 | **0.01102** | 12.37% |
| `neural_ltr` | 0.00569 | 0.00452 | 0.00465 | 0.00945 | 4.82% |
| `logistic_pointwise` | 0.00546 | 0.00412 | 0.00427 | 0.00972 | 2.61% |
| `popularity_ranker` | 0.00282 | 0.00216 | 0.00220 | 0.00488 | 0.01% |

### Phase 7 — Production Recommendation Serving API (`Complete`)
- FastAPI backend (`src/api/`), lifespan model loading, `run_in_threadpool` execution, OpenAPI `/docs` and `/redoc`, structured error responses, `X-Request-ID` logging, Docker config.

### Phase 8 — Low-Latency Optimization, Security & Observability (`Complete`)
- Persisted `FaissANNVectorIndex` (`IndexHNSWFlat`, `M=32`, `efConstruction=128`, `efSearch=128`): `Recall@10 = 0.9940`, standalone P50 `5.606 ms` vs `31.498 ms` exact.
- Read-only cached active factors in `ImplicitMFRecommender`.
- Bounded-cardinality Prometheus `/metrics` + OpenTelemetry tracing (`src/observability/`).
- Constant-time API key auth, single-worker sliding-window rate limiting, `1 MiB` body cap, security headers (`src/api/security.py`).

### Phase 9 — CI/CD, Frontend & Release Prep
- GitHub Actions CI/CD (`.github/workflows/ci.yml`) running `ruff`, `pytest`, frontend checks, Docker Buildx, and GHCR push on `main`.
- Verified production Docker Compose override (`docker-compose.prod.yml`) and Prometheus alerts (`deploy/alerts.yml`).
- Full-stack React + TypeScript storefront (`frontend/`). *(Note: local Node.js was unavailable in the build sandbox, so frontend checks are wired into CI for verification.)*

---

## 5. Verified Performance Benchmarks (`cache_enabled=False`)

From `reports/phase-8/phase-8-final-report.md` and `reports/phase-8/load_test_results.md`:

| Metric | Phase 7 Baseline P50 | Phase 8 Optimized P50 | Improvement |
| :--- | ---: | ---: | :--- |
| `GET /recommendations/{user_id}` (warm, `k=10`) | 493.73 ms | **43.46 ms** | **11.4x faster** |
| `source_content_based` | 359.56 ms | **13.50 ms** | **26.6x faster** |
| `source_implicit_als` | 92.36 ms | **7.84 ms** | **11.8x faster** |
| `GET /products/{id}/similar?method=content` | 40.47 ms | **12.05 ms** | **3.4x faster** |
| `tracemalloc` peak (10 warm requests) | 330.75 MB | **1.54 MB** | **-99.5%** |
| Top-10 Exact vs ANN Overlap (300 warm users) | — | **0.9997** | Identical `NDCG@10 = 0.01444` |

Multi-concurrency peak throughput on 2 vCPU: **`17.89 RPS` at concurrency 4** (`0.00%` error rate); steady-state RSS **`~1.06 GB`**.

---

## 6. API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Process liveness probe |
| `GET` | `/ready` | ML model, catalog, and ANN readiness probe |
| `GET` | `/metrics` | Prometheus metrics exposition |
| `GET` | `/products` | Search, filter (`category`), sort, and paginate catalog |
| `GET` | `/products/categories` | Validated categories with real product counts |
| `GET` | `/products/trending` | Trending items from `PopularityRecommender` |
| `GET` | `/products/{product_id}` | Full catalog metadata from `enriched_items.parquet` |
| `GET` | `/products/{product_id}/similar` | Similar products (`auto`, `content`, `collaborative`) |
| `GET` | `/recommendations/{user_id}` | Personalized Top-K recommendations + source attribution |
| `POST` | `/recommendations` | Structured single-user recommendation request |
| `POST` | `/recommendations/batch` | Bounded batch recommendations with partial-error isolation |
| `GET` | `/users/sample` | Anonymous sample numeric user IDs across activity levels |
| `GET` | `/users/{user_id}/history` | Recent anonymized training interactions |

---

## 7. Local Development Setup

### Backend (FastAPI)
```bash
uv sync --locked --group dev
uv run ruff check src tests scripts
uv run pytest --capture=sys -q
uv run uvicorn src.api.main:app --reload --port 8000
```

### Frontend (React + Vite)
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```
Open **http://localhost:5173** (API Swagger at **http://localhost:8000/docs**).

### Docker Compose (Local Dev & Production Mode)
```bash
# Dev mode (API + Prometheus)
docker compose --profile observability up -d --build

# Production mode (API key auth + memory/CPU limits + localhost-bound Prometheus)
cp .env.production.example .env  # set SHOPWISE_API_KEY and SHOPWISE_CORS_ORIGINS
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile observability up -d --build

# Optional containerized frontend profile
docker compose --profile frontend up -d --build shopwise-frontend
```

---

## 8. Cloud Deployment & Security

- Full hosting comparison (Hugging Face Spaces, Fly.io, Render, Railway, Cloud Run, EC2/VM), artifact checklist (~570 MB runtime subset), and Nginx server-side `X-API-Key` proxy template: [`docs/deployment/cloud-deployment-guide.md`](docs/deployment/cloud-deployment-guide.md) and [`deploy/nginx-gateway.conf`](deploy/nginx-gateway.conf).
- Security review & limitations: [`docs/security/security-review.md`](docs/security/security-review.md).
- Demo walkthrough & screenshot checklist: [`docs/testing/validation-and-demo-script.md`](docs/testing/validation-and-demo-script.md).
- Final engineering reports: [`reports/final/`](reports/final/).

---

## 9. Known Limitations & Future Improvements

- Real user account authentication / authorization is not implemented (frontend uses anonymous dataset IDs).
- `enriched_items.parquet` does not contain product image URLs (UI renders clean category placeholders).
- `GET /products` scans the in-memory catalog dict (`112,565` items); migrate to PostgreSQL FTS / OpenSearch for high-concurrency search.
- Rate limiter and TTL cache are single-worker in-memory; add Redis or API gateway limits for multi-replica scaling.
- Future: live interaction event ingestion, automated retraining & drift monitoring, `httpx2` migration for `StarletteTestClient`.

---

## 10. Dataset

**Amazon Reviews 2023 (`All_Beauty`)** — McAuley Lab (May 1996 – September 2023). See [`docs/data-card.md`](docs/data-card.md).
