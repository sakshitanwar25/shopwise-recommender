# Frontend Architecture (`frontend/`)

## Stack
- **React 19** + **TypeScript (strict mode)**
- **Vite 6** + **Tailwind CSS v4** (`@tailwindcss/vite`)
- **React Router v7** (client-side SPA routes)
- **TanStack Query v5** (caching, retries, loading/error states)
- **Lucide React** (clean iconography)
- **Recharts** (candidate source attribution & history category mix charts)
- **Vitest** + **React Testing Library** (unit & route integration tests)

## Directory Layout
```text
frontend/
  src/
    app/App.tsx                        # Providers + routes
    api/client.ts                      # Centralized fetch wrapper, timeout, typed ApiError
    api/endpoints.ts                   # Typed ShopWise API client
    types/api.ts                       # Exact TypeScript mirrors of FastAPI Pydantic schemas
    hooks/useShopwiseQueries.ts        # React Query hooks
    hooks/useUserProfile.tsx           # Anonymous demo user selector + local recently viewed
    utils/format.ts                    # Honest price/rating/explanation formatting helpers
    components/
      common/ (Badge, CategoryVisual, States)
      layout/ (Layout, Navbar, Footer)
      products/ProductCard.tsx
      recommendations/ (RecommendationCard, SourceBreakdownChart, UserSwitcher)
    pages/
      HomePage.tsx                     # /
      DiscoverPage.tsx                 # /discover
      ProductDetailPage.tsx            # /products/:productId
      RecommendationsPage.tsx          # /recommendations
      DashboardPage.tsx                # /dashboard
    __tests__/                         # Vitest unit & route tests
```

## Honesty & Security Principles
- **Zero fabricated data:** Every product, category count, trending score, recommendation, similarity score, and latency value comes directly from the FastAPI API. Missing prices/ratings render as `"Price unavailable"` / `"No rating"`.
- **No fake imagery:** Because `enriched_items.parquet` does not store image URLs, product cards render clean category-coded vector placeholders instead of broken or fake stock photos.
- **Honest user identification:** Explicitly discloses that real account auth is not implemented and provides anonymous numeric Amazon Reviews 2023 demo profiles (`GET /users/sample`) plus cold-start testing.
- **No browser secrets:** Never embed `SHOPWISE_API_KEY` in `VITE_*` variables; use a server-side proxy (`deploy/nginx-gateway.conf`) in authenticated deployments.
