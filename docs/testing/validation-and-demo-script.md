# Portfolio Demo Script & Screenshot Capture Checklist

## Live Demo Walkthrough (3–5 Minutes)

1. **Start Backend (Dev Mode for Direct Browser Access):**
   ```powershell
   docker compose --profile observability up -d shopwise-api prometheus
   ```
   Wait until `curl.exe http://localhost:8000/ready` reports `"status":"ready"`.
2. **Start Frontend (requires Node.js 20+ installed):**
   ```powershell
   cd frontend
   cp .env.example .env
   npm install
   npm run dev
   ```
   Open http://localhost:5173.
3. **Walkthrough Steps:**
   - **Landing Page (`/`)**: Highlight real category counts, live trending products from `PopularityRecommender`, and the `Engine Ready` pill.
   - **Discovery (`/discover`)**: Search `"serum"`, filter to `Skin Care`, sort by `Price: Low to High`, and paginate.
   - **Product Details (`/products/:productId`)**: Open a product, toggle **Similar Products** between `Content (FAISS)` and `Item-Item CF` to show both vector similarity and collaborative co-review retrieval.
   - **Personalized Recommendations (`/recommendations`)**: Switch between a `power` user and the `Cold-Start` profile to demonstrate personalized multi-source RRF + Learning-to-Rank output, candidate source attribution badges, Recharts breakdown, latency badge, and automatic popularity fallback.
   - **Dashboard (`/dashboard`)**: Show recent historical training reviews, category mix chart, and live `/ready` component health.
   - **Backend Ops**: Open http://localhost:8000/docs (Swagger UI) and http://localhost:9090/targets + `/alerts` (Prometheus).

## Screenshots to Capture Manually

*(Not fabricated automatically — browser/Node runtime was unavailable inside the build sandbox.)*

- `docs/screenshots/01-landing.png` — `/` Hero + Categories + Trending
- `docs/screenshots/02-discover.png` — `/discover` Search + Category Filter + Grid
- `docs/screenshots/03-product-detail.png` — `/products/:id` Metadata + Similar Products toggle
- `docs/screenshots/04-recommendations.png` — `/recommendations` User Switcher + Recharts Source Breakdown + Ranked Cards
- `docs/screenshots/05-dashboard.png` — `/dashboard` History + Readiness Card
- `docs/screenshots/06-swagger.png` — `http://localhost:8000/docs`
- `docs/screenshots/07-prometheus.png` — `http://localhost:9090/targets` & `/alerts`
