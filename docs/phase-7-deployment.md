# Phase 7: Docker Deployment Guide

## 1. Container Design

The ShopWise serving image is configured via:
- [Dockerfile](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/Dockerfile)
- [.dockerignore](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/.dockerignore)
- [docker-compose.yml](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/docker-compose.yml)
- [.env.example](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/.env.example)

Key container practices:
- **Reproducible `uv` build**: Uses `python:3.13-slim` + `ghcr.io/astral-sh/uv:0.6.14` with `uv sync --frozen --no-dev` so exact locked runtime dependencies install cleanly without dev packages or training scripts.
- **Externalized Model & Data Volume**: `.dockerignore` excludes `./data/`, keeping large datasets (`>150 MB` embeddings, ALS matrices, parquets) out of the image layer. Mount `./data:/app/data:ro` at runtime.
- **Non-Root Security**: Runs under non-privileged `shopwise` user.
- **Single-Worker Process Model**: Runs Uvicorn with `--workers 1` on port `8000` to share read-only memory structures across async threadpool workers without duplicating ~400 MB arrays per worker.
- **Healthcheck**: Probes `GET http://127.0.0.1:8000/health` every 30s (`start-period=60s`).

---

## 2. Expected Runtime Directory Structure (`/app/data`)

```text
data/
├── processed/
│   ├── train_interactions.parquet
│   ├── enriched_items.parquet
│   └── item_embeddings_v2.parquet
└── models/
    ├── best_ranker/
    │   ├── model.pkl
    │   └── metadata.json
    ├── item_item_cf/
    │   ├── config.json
    │   ├── similarity_matrix.npz
    │   └── interaction_matrix/
    └── implicit_als/
        ├── config.json
        ├── user_factors.npy
        ├── item_factors.npy
        └── interaction_matrix/
```

---

## 3. Deployment Commands

```bash
# Build and run with Docker Compose
docker compose up --build -d

# Check container logs and readiness
docker compose logs -f shopwise-api
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

*Environment Note*: In the local Windows sandbox environment used during Phase 7 validation, the Docker Desktop daemon / `docker compose` CLI plugin was not running (`docker_daemon: NOT_RUNNING`), so `Dockerfile`, `.dockerignore`, and `docker-compose.yml` were validated structurally via automated checks rather than executing an image build.
