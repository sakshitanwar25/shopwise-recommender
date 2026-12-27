# Cloud Deployment Guide & Provider Comparison

> **Cost & Authorization Boundary:** No paid cloud resources were created automatically. Every option below requires your own cloud account credentials and billing approval.

## 1. Runtime Resource & Artifact Requirements

Measured locally on the Phase 8 optimized backend (`--workers 1`):

| Resource | Measured Requirement | Recommended Minimum |
| :--- | :--- | :--- |
| RAM (Startup Peak) | ~1,263 MB RSS | **2 GB RAM** (4 GB comfortable headroom) |
| RAM (Steady State) | ~1,062 MB RSS | **2–4 GB RAM** |
| CPU | Saturates 2 cores at concurrency 4 (~17.89 RPS uncached) | **1–2 vCPU** |
| Disk (Runtime Artifacts) | **~570 MB** (`data/processed` + `data/models` subset) | **2 GB+ volume or object-storage fetch** |
| Container Image | `ghcr.io/sakshitanwar25/shopwise-recommender:latest` | Built by GitHub Actions CI |

### Required Runtime Artifacts (Never Committed to Git)

- `data/processed/train_interactions.parquet` (~40.8 MB)
- `data/processed/enriched_items.parquet` (~17.3 MB)
- `data/processed/item_embeddings_v2.parquet` (~159.9 MB) — optional if ANN index is intact, recommended for fallback
- `data/models/ann_index/` (~381.6 MB)
- `data/models/implicit_als/` (~135.0 MB)
- `data/models/best_ranker/` (~63 KB)
- `data/models/item_item_cf/` (~256 KB + interaction matrix)

## 2. Hosting Provider Comparison (2–4 GB RAM Docker Workloads, Researched 2026)

| Provider | 2 GB RAM (Always-On) | 4 GB RAM (Always-On) | Free Tier? | Notes for ShopWise |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Spaces (Docker)** | Free CPU (2 vCPU / 16 GB shared, **sleeps when idle**) or $9/mo PRO | Paid CPU add-ons (~$0.03/hr ≈ $22/mo) | **Yes (sleeps)** | Best **$0 portfolio demo** option if cold-sleep is acceptable; supports custom Dockerfiles. |
| **Fly.io** | ~$18–$33/mo (shared/perf) | ~$35–$66/mo | No permanent free tier (invoices <$5 waived) | Lowest always-on 2 GB cost; good volume support for `/app/data`. |
| **Render** | $25/mo (`1c-2g`) | $85/mo (`2c-4g`) | Free web tier is 512 MB (**too small**) | Simplest managed UI + persistent disk add-on + auto HTTPS. |
| **Railway** | ~$25–$30/mo metered | ~$50–$60/mo metered | $5/mo Hobby base plan credit | Very clean Docker/GitHub deploys; attaches volumes easily. |
| **Google Cloud Run** | ~$45–$55/mo always-on (**much less in request-based serverless**) | ~$110–$115/mo always-on | Monthly free vCPU/GiB-second allowance | Great pay-per-request demo option; download artifacts from GCS on startup or bake into a private Artifact Registry image. |
| **AWS EC2 / DigitalOcean / Hetzner VM** | ~$12–$24/mo | ~$20–$48/mo | Trial credits only | Runs existing `docker-compose.yml` + `docker-compose.prod.yml` + Prometheus + Nginx gateway verbatim. |

*Pricing is approximate as researched in 2026 and subject to change — verify directly on the provider's pricing page before provisioning.*

## 3. Recommended Portfolio Architecture

```mermaid
flowchart LR
    User["Browser User"] --> HTTPS["Vercel / Netlify / Cloudflare Pages OR Nginx TLS Gateway"]
    HTTPS --> SPA["React + Vite SPA (frontend/)"]
    SPA -->|"HTTPS /api/* (no secrets in browser)"| GW["Reverse Proxy / BFF (injects X-API-Key)"]
    GW --> API["FastAPI Container (ghcr.io/...:latest, 2-4 GB RAM)"]
    API --> ART["Read-Only Artifacts Volume / S3 / GCS (~570 MB)"]
    PROM["Prometheus (private network)"] -->|"GET /metrics"| API
```

## 4. Exact Production Security Checklist

1. **Frontend:** Set `VITE_API_BASE_URL=/api` (same-origin proxy) or your HTTPS proxy URL. **Never put `SHOPWISE_API_KEY` in any `VITE_*` variable.**
2. **Backend:** Set `SHOPWISE_API_AUTH_ENABLED=true`, strong random `SHOPWISE_API_KEY` in platform secrets manager, `SHOPWISE_CORS_ORIGINS` restricted to the frontend origin, and `SHOPWISE_RATE_LIMIT_ENABLED=true`.
3. **Proxy/Gateway:** Use [`deploy/nginx-gateway.conf`](../../deploy/nginx-gateway.conf) as a template to terminate TLS, inject `X-API-Key` server-side, and block public access to `/metrics`.
4. **Scaling:** The in-memory `SlidingWindowRateLimiter` is **single-worker only**. Use API gateway or Redis rate limiting if scaling past 1 replica.
5. **Artifacts:** Upload only the runtime subset (~570 MB) to a private S3/GCS/R2 bucket or persistent volume mounted at `/app/data:ro`.

## 5. Step-by-Step Deployment (VM + Docker Compose)

```bash
# 1. On the VM (with Docker + Compose installed, 4 GB RAM recommended)
git clone https://github.com/sakshitanwar25/shopwise-recommender.git
cd shopwise-recommender

# 2. Copy runtime artifacts into ./data (via scp, rclone, or aws s3 sync)
# 3. Configure secrets
cp .env.production.example .env
# Edit .env: set SHOPWISE_API_KEY and SHOPWISE_CORS_ORIGINS

# 4. Pull prebuilt image and start API + Prometheus + Frontend
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile observability --profile frontend up -d

# 5. Verify probes
curl -f http://127.0.0.1:8000/health
curl -f http://127.0.0.1:8000/ready
```
