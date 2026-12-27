# ShopWise Frontend

Modern React + TypeScript + Vite + Tailwind CSS shopping discovery UI backed by the live ShopWise FastAPI recommendation engine.

## Features

- **Landing Page (`/`)**: Hero search bar, real category counts (`GET /products/categories`), and live trending essentials from `PopularityRecommender` (`GET /products/trending`).
- **Product Discovery (`/discover`)**: Keyword search, category filtering, sorting, pagination, skeletons, empty and error states (`GET /products`).
- **Product Details (`/products/:productId`)**: Catalog metadata, ratings, descriptions, and live similar products (`GET /products/{id}/similar`) with `Auto`, `Content (FAISS)`, and `Item-Item CF` switching.
- **Personalized Recommendations (`/recommendations`)**: Honest anonymous demo user selector (`GET /users/sample`), custom user ID and cold-start fallback testing, candidate-source attribution badges, explanations, latency badge, and Recharts source breakdown (`GET /recommendations/{user_id}`).
- **Personalized Dashboard (`/dashboard`)**: Recent historical training reviews (`GET /users/{id}/history`), category mix chart, top picks, and live backend readiness status (`GET /ready`).

## Local Development

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open http://localhost:5173 (requires the ShopWise FastAPI backend running on `http://127.0.0.1:8000` with `SHOPWISE_API_AUTH_ENABLED=false` for direct browser access, or behind a server-side proxy that injects `X-API-Key`).

## Scripts

- `npm run dev` — Start Vite dev server
- `npm run typecheck` — Strict TypeScript check (`tsc --noEmit`)
- `npm run lint` — ESLint check
- `npm test` — Vitest + React Testing Library unit/route tests
- `npm run build` — Production build to `dist/`

## Security Note

Never put `SHOPWISE_API_KEY` or any backend secret in `VITE_*` variables. Anything prefixed with `VITE_` is embedded into public browser JavaScript. For authenticated production deployments, proxy `/api` through Nginx or a backend-for-frontend (BFF) that attaches credentials server-side.
