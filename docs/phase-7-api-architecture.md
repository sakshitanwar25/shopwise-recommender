# Phase 7: Production Recommendation Serving API Architecture

## 1. Layered Serving Architecture

```text
Client Application
       |
       v
FastAPI + Uvicorn (workers=1) + RequestLoggingMiddleware (X-Request-ID) + CORS
       |
       v
Pydantic Request/Response Validation (src/api/schemas/)
       |
       v
Non-Blocking Execution (starlette.concurrency.run_in_threadpool + asyncio timeout)
       |
       v
RecommendationService (src/api/services/recommendation_service.py)
       |
       v
ModelService Singleton (loaded once at FastAPI lifespan startup)
   ├── CompactHistoryStore (sorted NumPy binary-search index over train, ~14 MB)
   ├── ProductCatalog (112,565 items, categories, metadata)
   ├── Phase 5 CandidateGenerationOrchestrator (Pop + CB + ItemItemCF + ImplicitALS)
   └── Phase 6 RankedRecommendationEngine (40-feature extractor + NeuralLTR / HistGBDT / Linear)
```

---

## 2. Package Layout (`src/api/`)

| Module | Responsibility |
| --- | --- |
| `src/api/config.py` | Environment-driven `ApiSettings` (`SHOPWISE_*` prefix, `.env`, strict limits) |
| `src/api/exceptions.py` | Exception hierarchy (`400`, `404`, `500`, `503`, `504`) and non-leaky JSON handlers |
| `src/api/dependencies.py` | App-state DI helpers and `run_blocking_inference` threadpool + timeout wrapper |
| `src/api/middleware/request_logging.py` | `RequestLoggingMiddleware` assigning `X-Request-ID` and logging route latency |
| `src/api/schemas/common.py` | `HealthResponse`, `ReadinessResponse`, `ErrorResponse` |
| `src/api/schemas/recommendations.py` | Single/batch request & response schemas, positive 64-bit ID & 10-category validation |
| `src/api/schemas/products.py` | `ProductDetailResponse`, `SimilarProductsResponse`, `SimilarProductItem` |
| `src/api/services/model_service.py` | `CompactHistoryStore`, `ProductCatalog`, `ModelService` lifecycle & artifact checks |
| `src/api/services/recommendation_service.py` | Top-K, category filtering, seen exclusion, bounded batching & partial error isolation |
| `src/api/routes/health.py` | `GET /health`, `GET /ready` |
| `src/api/routes/recommendations.py` | `GET /recommendations/{user_id}`, `POST /recommendations`, `POST /recommendations/batch` |
| `src/api/routes/products.py` | `GET /products/{product_id}`, `GET /products/{product_id}/similar` |
| `src/api/main.py` | `create_app`, lifespan initialization/shutdown, middleware, router registration |

---

## 3. Model Lifecycle & Memory Design

1. **Lazy ML Imports & Fast Startup**: `src/api/main.py` avoids importing heavy ML frameworks (`torch`, `sklearn`, `polars`) at module import time when `create_app` is configured without startup loading; `ModelService.load_models()` performs lazy initialization once inside FastAPI `lifespan` (~`15.5–16.3s` full load).
2. **Compact Memory History Index (`CompactHistoryStore`)**: Instead of retaining 485k raw interaction dicts in RAM, startup sorts `train_interactions.parquet` once by `(user_id, event_ts, item_id)` into contiguous `int64`/`float32` NumPy arrays (~`14 MB`) supporting $O(\log N)$ user lookup.
3. **Explicit Readiness Isolation**: Missing or invalid artifacts are recorded using logical component names (`ranking_model`, `product_catalog`, etc.) without leaking local paths; `/health` remains `200`, while `/ready` and recommendation endpoints fail fast with `503 Service Unavailable`.
4. **Concurrency & Workers**: CPU-bound matrix/ranking inference runs off the event loop via `run_in_threadpool` with configurable `SHOPWISE_REQUEST_TIMEOUT_SECONDS`. Uvicorn runs with `--workers 1` so immutable embeddings (`152 MB`) and ALS factors (`115 MB`) are never duplicated across worker processes.
