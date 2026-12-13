# Phase 7: ShopWise Recommendation API Usage Guide

## 1. Local Development Workflow

```bash
# 1. Inspect or copy environment variables (optional; defaults point to ./data)
cp .env.example .env

# 2. Start the FastAPI server locally (http://127.0.0.1:8000)
uv run python -m scripts.run_api

# 3. Interactive OpenAPI / Swagger UI
# Open: http://127.0.0.1:8000/docs  or  http://127.0.0.1:8000/redoc
# Schema: http://127.0.0.1:8000/openapi.json

# 4. Run automated API + regression test suite
uv run pytest tests/api/ -v
uv run pytest -v
uv run ruff check src tests scripts

# 5. Run live smoke test and API benchmark against trained Phase 5-6 models
uv run python -m scripts.smoke_test_api
uv run python -m scripts.benchmark_api
```

---

## 2. Endpoints & Examples

### A. Liveness (`GET /health`)

```json
{
  "status": "healthy",
  "service": "shopwise-recommender",
  "version": "0.1.0"
}
```

### B. Readiness (`GET /ready`)

Returns `200 OK` when ready, or `503 Service Unavailable` when any artifact/component is missing.

```json
{
  "status": "ready",
  "candidate_generator": "ready",
  "ranking_model": "ready",
  "feature_extractor": "ready",
  "product_catalog": "ready",
  "missing_artifacts": [],
  "detail": null
}
```

### C. Single-User Recommendations (`GET /recommendations/{user_id}` & `POST /recommendations`)

- **Query parameters (`GET`)**: `k` (`1..100`, default `10`), `exclude_seen` (`true`), `category` (one of the 10 taxonomy categories), `include_scores` (`true`).
- **Cold-start users**: Unknown `user_id` values safely trigger `used_fallback: true` (`"zero_history_cold_start"`), returning top ranked popularity items matching any requested `category`.

Example `POST /recommendations` request:

```json
{
  "user_id": 999999999999,
  "k": 5,
  "exclude_seen": true,
  "category": null,
  "include_scores": true
}
```

Observed response (`smoke_test_api.py`):

```json
{
  "user_id": 999999999999,
  "recommendations": [
    {
      "product_id": 6539664766453423612,
      "rank": 1,
      "score": 0.019672,
      "sources": ["popularity"],
      "inferred_category": "Other",
      "product_title": "Segbeauty empty bottle 160083"
    }
  ],
  "count": 5,
  "used_fallback": true,
  "fallback_reason": "zero_history_cold_start",
  "latency_ms": 61.981
}
```

Valid `category` values: `Beauty Tools & Accessories`, `Eye Makeup`, `Fragrance & Deodorants`, `Hair Care & Styling`, `Hair Removal`, `Makeup`, `Nail Care`, `Other`, `Personal Care`, `Skin Care`.

### D. Batch Recommendations (`POST /recommendations/batch`)

- Processes up to `SHOPWISE_MAX_BATCH_SIZE` (`100`) users in one vectorized Phase 5 + Phase 6 batch call.
- Preserves input user ordering and isolates per-user errors with `"status": "ok" | "error"`.

### E. Product Details (`GET /products/{product_id}`) & Similar Products (`GET /products/{product_id}/similar`)

- `GET /products/{product_id}` returns real catalog metadata from `enriched_items.parquet` (`404` if not found; no fabricated fields).
- `GET /products/{product_id}/similar?k=10&method=auto` supports `auto` (Item-Item CF when edges exist, falling back to MiniLM cosine similarity), `content`, and `collaborative`.

---

## 3. Error Codes & Security Defaults

- `400 Bad Request`: Out-of-bounds business validation (unsupported category query or batch > `max_batch_size`).
- `404 Not Found`: Unknown `product_id`.
- `422 Unprocessable Content`: Pydantic schema violation (`user_id <= 0`, non-numeric ID, `k <= 0`, empty batch).
- `503 Service Unavailable`: Required model or catalog artifact missing or unready.
- `504 Gateway Timeout`: Synchronous inference exceeded `SHOPWISE_REQUEST_TIMEOUT_SECONDS`.
- **Notice**: Authentication/API-key enforcement is intentionally outside local Phase 7 scope; place the service behind an API gateway / TLS + auth middleware and tighten `SHOPWISE_CORS_ORIGINS` before public network exposure.
