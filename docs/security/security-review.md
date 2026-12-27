# Security Review & Known Limitations

## Controls Implemented & Verified

| Control | Implementation | Status |
| :--- | :--- | :--- |
| API Key Authentication | Constant-time `hmac.compare_digest` in `src/api/security.py` (`SHOPWISE_API_AUTH_ENABLED`) | Implemented & verified (`401` on missing/invalid key, live Docker prod test passed) |
| Rate Limiting | Thread-safe `SlidingWindowRateLimiter` (`429` + `Retry-After`) | Implemented & verified (single-worker only) |
| Request Body Size Limit | `max_request_body_bytes` (default 1 MiB, returns `413`) | Implemented & verified |
| Security Headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` | Implemented & verified |
| CORS Restrictions | Explicit `SHOPWISE_CORS_ORIGINS` allowlist (`allow_credentials=False`) | Implemented & verified |
| Non-Root Container | `USER shopwise` in `Dockerfile`, read-only `./data:/app/data:ro` mount | Implemented & verified |
| Secret Hygiene | `.env`, `.env.*` (except `.example`), and `data/` excluded from git | Verified via `git status` |
| Frontend Secret Safety | Zero `SHOPWISE_API_KEY` or secrets in `frontend/`; Nginx BFF proxy template provided | Implemented |
| Metrics Cardinality | Route templates only (`/recommendations/{user_id}`); zero `user_id`/`product_id`/API keys in labels | Verified via Prometheus family parser test |

## Known Security Limitations (Do Not Overclaim)

1. **No user account authentication / authorization:** User switching in the frontend selects anonymous public numeric dataset IDs. Real end-user accounts require proper auth (OAuth/JWT/sessions + password hashing) before storing personal data.
2. **Single-worker rate limiter:** `SlidingWindowRateLimiter` is in-memory per container process. Horizontal scaling requires gateway/ingress or Redis rate limiting.
3. **No TLS termination inside Uvicorn:** Production deployments must terminate HTTPS at a reverse proxy (`deploy/nginx-gateway.conf`), load balancer, or managed PaaS ingress.
4. **No automated dependency vulnerability scan in CI yet:** Adding `pip-audit` / `npm audit` / Trivy image scanning to `.github/workflows/ci.yml` is recommended before handling sensitive production traffic.
5. **Local `X-Forwarded-For` trust:** Trusting the first `X-Forwarded-For` entry assumes a trusted reverse proxy overwrites/sanitizes client headers.
