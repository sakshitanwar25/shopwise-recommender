# Final Project Report — ShopWise Recommender

## Executive Summary
ShopWise Recommender is a complete, end-to-end AI-powered beauty product discovery and recommendation system built on the Amazon Reviews 2023 (`All_Beauty`) dataset. It spans data engineering (Phases 1–2), content/hybrid/collaborative filtering (Phases 3–4), multi-source candidate generation (Phase 5), Learning-to-Rank (Phase 6), FastAPI production serving (Phase 7), FAISS ANN low-latency optimization, security, and observability (Phase 8), Docker + GitHub Actions CI/CD + GHCR publishing (Phase 9), and a modern React + TypeScript + Tailwind CSS frontend (`frontend/`).

## Portfolio Positioning Copy

### GitHub Repository Description
> End-to-end AI recommendation platform (Amazon Reviews 2023) featuring multi-source candidate generation, FAISS HNSW retrieval (11.4x latency speedup), Learning-to-Rank, FastAPI, Prometheus/OpenTelemetry observability, Docker CI/CD, and a React + TypeScript storefront.

### Resume Bullet Points (Accurate, No Fabricated Business Claims)
- Built an end-to-end personalized recommendation engine on **Amazon Reviews 2023 (`All_Beauty`, 694,252 split interactions, 112,565 items)** covering Polars ETL, temporal evaluation, Popularity, Content-Based (`all-MiniLM-L6-v2`), Item-Item CF, Implicit ALS, RRF multi-source candidate generation, and Learning-to-Rank (`+23.6%` Test NDCG@10 with `weighted_linear` vs `phase5_fusion`).
- Optimized FastAPI serving latency by **11.4× (`493.7 ms → 43.5 ms` uncached P50)** and cut 10-request transient memory allocations by **99.5% (`330.8 MB → 1.54 MB`)** via a persisted **FAISS HNSW index (`0.9940` Recall@10, `0.9997` Top-10 overlap)** and read-only cached ALS factors.
- Engineered production serving controls including constant-time API key authentication, thread-safe sliding-window rate limiting, bounded-cardinality Prometheus `/metrics` with alert rules, OpenTelemetry tracing, Docker Compose prod overrides, and GitHub Actions CI/CD publishing to GHCR.
- Built a responsive **React 19 + TypeScript + Vite + Tailwind CSS** storefront integrating live catalog search, category discovery, product detail views, FAISS/CF similar-product switching, anonymous user switching, cold-start fallback UX, and Recharts source-attribution visualizations.

### LinkedIn Project Summary
> Completed **ShopWise Recommender**, an end-to-end AI-powered recommendation platform built from scratch using real Amazon Reviews 2023 (`All_Beauty`) data. It combines multi-source candidate generation (Popularity, MiniLM Content Embeddings, Item-Item CF, Implicit ALS), Learning-to-Rank re-ranking, a persisted FAISS HNSW ANN index (11.4× lower single-user P50 latency with 0.9997 Top-10 overlap), FastAPI serving with Prometheus/OpenTelemetry observability, Docker + GitHub Actions CI/CD to GHCR, and a full-stack React + TypeScript storefront.
