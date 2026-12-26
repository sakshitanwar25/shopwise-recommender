# Phase 8 Deployment & Operations Guide

## 1. Container Architecture (`Dockerfile`, `docker-compose.yml`)
- **Base Image:** `python:3.13-slim` with `uv` frozen lockfile installation (`uv sync --frozen --no-dev`).
- **Single-Worker Execution:** `CMD [".venv/bin/uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]` avoids duplicating in-memory embeddings, HNSW graph structures, and ALS factor arrays across forked processes.
- **Non-Root User:** Runs under unprivileged `shopwise` UID with read-only mount `./data:/app/data:ro`.
- **External Model Artifacts:** `.dockerignore` excludes `data/` from build contexts; prebuilt Phase 4–6 artifacts and `data/models/ann_index/` are mounted cleanly at runtime.

---

## 2. Launching the Stack

### API Only (Default)
```bash
docker compose up -d --build shopwise-api
```

### API + Prometheus Observability Profile
```bash
docker compose --profile observability up -d --build
```
- API & Swagger UI: `http://localhost:8000/docs`
- Readiness Probe: `http://localhost:8000/ready` (verifies `ann_index`, `candidate_generator`, `ranking_model`, `feature_extractor`, `product_catalog`)
- Prometheus Metrics: `http://localhost:8000/metrics`
- Prometheus UI (when `--profile observability` active): `http://localhost:9090`

---

## 3. Environment Configuration Summary (`.env.example`)
See `.env.example` for the complete variable reference:
- `SHOPWISE_USE_ANN_INDEX` (`true`), `SHOPWISE_ANN_INDEX_DIR` (`data/models/ann_index`)
- `SHOPWISE_CACHE_ENABLED` (`true`), `SHOPWISE_CACHE_MAX_ENTRIES` (`1024`), `SHOPWISE_CACHE_TTL_SECONDS` (`300`)
- `SHOPWISE_METRICS_ENABLED` (`true`), `SHOPWISE_OTEL_ENABLED` (`false`), `SHOPWISE_OTEL_EXPORTER_ENDPOINT`
- `SHOPWISE_API_AUTH_ENABLED` (`false`), `SHOPWISE_API_KEY`, `SHOPWISE_RATE_LIMIT_ENABLED` (`true` in compose)

---

## 4. Docker Daemon Note on This Windows Host
In the current development workstation session, the Docker CLI binary is installed while the Docker Desktop Linux engine daemon was not running, so `Dockerfile` and `docker-compose.yml` were verified statically by inspection; container image build and compose startup should be validated where a Docker daemon is active.
