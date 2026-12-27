# System Architecture & Diagrams

All diagrams below reflect the actual implemented codebase as of Phase 8 + Phase 9 + Frontend integration.

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (frontend/)"]
        UI["React 19 + TypeScript + Vite + Tailwind CSS"]
        RQ["TanStack Query Server State"]
        UI --> RQ
    end

    subgraph Edge["Edge / Gateway"]
        PROXY["Nginx / Reverse Proxy (TLS + Server-Side X-API-Key)"]
    end

    subgraph API["FastAPI Backend (src/api/)"]
        SEC["SecurityMiddleware (Auth, Rate Limit, 1 MiB Body Cap, Headers)"]
        OBS["ObservabilityMiddleware (Prometheus + OpenTelemetry)"]
        LOG["RequestLoggingMiddleware (X-Request-ID)"]
        ROUTES["Routers: /health, /ready, /metrics, /products, /recommendations, /users"]
        SVC["RecommendationService + Bounded TTL Cache"]
        SEC --> OBS --> LOG --> ROUTES --> SVC
    end

    subgraph Engine["ML Serving Engine (ModelService)"]
        CAT["ProductCatalog (enriched_items.parquet)"]
        HIST["CompactHistoryStore (Sorted NumPy Arrays)"]
        CG["Phase 5 CandidateGenerationOrchestrator (RRF Fusion)"]
        FE["Phase 6 RankingFeatureExtractor (40 Features)"]
        LTR["Phase 6 Ranker (best_ranker / NeuralLTR / WeightedLinear)"]
        SVC --> CAT
        SVC --> HIST
        SVC --> CG --> FE --> LTR
    end

    subgraph Sources["Retrieval Sources"]
        POP["PopularityRecommender (time-decayed)"]
        CB["ContentBasedRecommender + FAISS HNSW ANN"]
        IICF["ItemItemCFRecommender (sparse cosine)"]
        ALS["ImplicitMFRecommender (cached read-only factors)"]
        CG --> POP
        CG --> CB
        CG --> IICF
        CG --> ALS
    end

    subgraph Monitoring["Observability"]
        PROM["Prometheus (deploy/prometheus.yml + alerts.yml)"]
        OTEL["OTLP HTTP Exporter (optional)"]
        PROM -->|"GET /metrics"| ROUTES
        OBS -.-> OTEL
    end

    RQ -->|"HTTPS JSON"| PROXY --> SEC
```

## 2. Recommendation Request Lifecycle

```mermaid
sequenceDiagram
    participant U as User / React UI
    participant A as FastAPI Router
    participant S as RecommendationService
    participant C as Bounded TTL Cache
    participant H as CompactHistoryStore
    participant O as Phase 5 Orchestrator
    participant R as Phase 6 LTR Ranker

    U->>A: GET /recommendations/{user_id}?k=12
    A->>S: run_in_threadpool(recommend_for_user)
    S->>C: Check (model_gen, user_id, params)
    alt Cache Hit
        C-->>S: Cached RecommendationResponse
    else Cache Miss
        S->>H: O(log N) binary search history
        H-->>S: Past interactions
        S->>O: Generate candidates (Pop + CB/FAISS + IICF + ALS)
        O-->>S: RRF-fused pool with source attribution
        S->>R: Extract 40 features & rank pool
        R-->>S: Ranked Top-K + fallback flags
        S->>C: Store bounded TTL entry
    end
    S-->>A: RecommendationResponse + latency_ms
    A-->>U: 200 JSON (cards + source badges + chart)
```

## 3. CI/CD Pipeline (`.github/workflows/ci.yml`)

```mermaid
flowchart LR
    PUSH["Push / PR to main"] --> LT["lint-and-test (uv 0.12.10, ruff, pytest)"]
    PUSH --> FE["frontend-check (Node 22, typecheck, eslint, vitest, vite build)"]
    LT --> DB["docker-build (Buildx + Dockerfile)"]
    FE --> DB
    DB -->|"push on main"| GHCR["ghcr.io/sakshitanwar25/shopwise-recommender"]
```
