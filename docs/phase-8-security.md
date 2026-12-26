# Phase 8 API Security Hardening (`src/api/security.py`)

## 1. Controls Implemented

1. **Optional Constant-Time API Key Authentication**
   - Enabled via `SHOPWISE_API_AUTH_ENABLED=true` and `SHOPWISE_API_KEY=<secret>`.
   - Verified in constant time using `hmac.compare_digest` against the configured header (`SHOPWISE_API_KEY_HEADER`, default `X-API-Key`).
   - Fails closed (`401 Unauthorized` with structured `ErrorResponse`) if `SHOPWISE_API_AUTH_ENABLED=true` and `SHOPWISE_API_KEY` is unset/empty.
   - Public operational endpoints (`/health`, `/ready`, `/metrics`, `/docs`, `/redoc`, `/openapi.json`) remain exempt for Kubernetes probes and Prometheus scraping.
   - Raw API keys are never written to application logs or metrics.

2. **Configurable In-Memory Rate Limiting (Single-Worker)**
   - Enabled via `SHOPWISE_RATE_LIMIT_ENABLED=true`, bounded by `SHOPWISE_RATE_LIMIT_PER_MINUTE` (default `120`) and `SHOPWISE_RATE_LIMIT_WINDOW_SECONDS` (default `60`).
   - Implemented via thread-safe `SlidingWindowRateLimiter` with bounded client-key tracking (`max_keys=10000`) and stale entry eviction.
   - Rejects excess traffic with `429 Too Many Requests`, structured JSON `ErrorResponse`, `Retry-After` header, and `shopwise_rate_limited_requests_total` metric increment.
   - **Important Architectural Limitation:** State is local to a single Python worker process (`--workers 1`). Horizontally scaled multi-replica or multi-worker deployments must enforce global limits at an API gateway, Envoy/NGINX ingress, or shared Redis backend.

3. **Request Body Size Guard**
   - `SHOPWISE_MAX_REQUEST_BODY_BYTES` (default `1,048,576` bytes / `1 MiB`).
   - Rejects oversized payloads (both via `Content-Length` pre-check and buffered body length inspection on `POST`/`PUT`/`PATCH`) with `413 Content Too Large`.

4. **Security Response Headers & Restrictive CORS**
   - Attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store`.
   - CORS explicitly restricts allowed methods (`GET`, `POST`) and headers (`Content-Type`, `X-Request-ID`, `X-API-Key`) to configured `SHOPWISE_CORS_ORIGINS`.

5. **Non-Leaky Error Handling**
   - Missing artifacts report logical component names (`ranking_model`, `product_catalog`) without exposing host filesystem paths.
   - Unhandled internal errors return uniform JSON `ErrorResponse` payloads with `request_id` correlation.
