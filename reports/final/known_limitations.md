# Known Limitations

1. **No real user accounts or authentication:** The frontend switches between anonymous public numeric IDs from Amazon Reviews 2023. It is not a multi-tenant production account system.
2. **No product images in dataset:** `enriched_items.parquet` does not store image URLs, so the UI uses clean category-coded vector placeholders instead of fake stock photography.
3. **In-memory catalog search:** `GET /products` scans the loaded `ProductCatalog` dict in memory (`112,565` items). For very high concurrency or fuzzy full-text search, move catalog search to PostgreSQL FTS / OpenSearch / SQLite FTS5.
4. **Single-worker rate limiter & cache:** `SlidingWindowRateLimiter` and `_BoundedTTLCache` live in worker memory. Multi-replica cloud deployments need gateway or Redis-backed rate limiting and optional shared caching.
5. **No live interaction feedback loop:** Browsing/clicking in the UI updates browser `localStorage` for "Recently Viewed" only; it does not mutate the fitted offline training dataset or online models.
6. **Node.js unavailable locally:** Frontend build/typecheck/lint/Vitest tests are wired into `.github/workflows/ci.yml` (`frontend-check`), but could not be executed locally inside this sandbox without Node.js installed.
7. **Starlette deprecation notice:** `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` Harmless for runtime (`--no-dev`), planned for a future `httpx2` migration alongside `scripts/load_test_api.py`.
8. **Windows OneDrive file locking:** Keeping `.venv` and `.git` inside OneDrive can cause `ReadOnly` attribute locks during `uv sync` and `git gc --auto`.
9. **No public cloud deployment yet:** Provisioning paid infrastructure requires explicit user authorization, account credentials, and artifact upload (~570 MB).
10. **Repository artifact hygiene:** The empty 0-byte `uv` file in the root directory is still tracked in git (left untouched as requested).
