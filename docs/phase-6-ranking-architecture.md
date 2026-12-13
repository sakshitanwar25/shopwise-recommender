# Phase 6: Learning-to-Rank System Architecture

## 1. End-to-End Two-Stage Pipeline

```text
User Request (user_id, history, context)
   │
   ▼
Phase 5: CandidateGenerationOrchestrator (src/candidate_generation/)
   ├── Popularity + Content-Based + Item-Item CF + Implicit ALS
   └── Weighted RRF Merge & Fallback -> Unified Pool (<= 200 MergedCandidate)
   │
   ▼
Phase 6: RankingFeatureExtractor (src/ranking/feature_extractor.py)
   ├── Source features (raw scores, 1/rank, source_count, fusion_score)
   ├── Historical User & Item stats (zero future target/catalog leakage)
   ├── Safe static item metadata (category ID, price log1p, completeness)
   └── Vectorized User-Item affinity (live MiniLM cosine, ALS dot, cat match)
   │
   ▼  (M x 40 float32 feature matrix)
Phase 6: BaseRanker (HistGBDTRanker | NeuralLTRRanker | WeightedLinearRanker)
   └── Predicted relevance scores + deterministic (-score, item_id) sort
   │
   ▼
RankedRecommendationEngine (src/ranking/inference.py)
   ├── Cold-start / negative-only fallback -> preserves Phase 5 order
   ├── Ranker error fallback -> degrades cleanly to Phase 5 fusion
   └── Top-K RankedRecommendation list + latency telemetry + optional diagnostics
```

---

## 2. Package Layout (`src/ranking/`)

| Module | Purpose |
| --- | --- |
| `src/ranking/config.py` | Frozen dataclasses for dataset construction, GBDT, Neural LTR, and Linear weights |
| `src/ranking/feature_schema.py` | Canonical ordered `FEATURE_NAMES` (`40` features), `CATEGORY_TO_ID`, descriptions |
| `src/ranking/feature_extractor.py` | `HistoricalStatisticsStore`, `load_static_item_metadata`, `RankingFeatureExtractor` |
| `src/ranking/label_builder.py` | Relevance labeling (`graded_rating`, `binary_positive`, `binary_interaction`) |
| `src/ranking/negative_sampling.py` | Stratified hard + uniform negative sampler preserving all positive group members |
| `src/ranking/training_data.py` | Contiguous grouped `RankingDataset` (`.npz` + `.json` serialization) & builder |
| `src/ranking/ranker.py` | `BaseRanker` interface, 4 baselines, `HistGBDTRanker`, `NeuralLTRRanker` (`pairwise_ndcg`/`listnet`) |
| `src/ranking/evaluation.py` | Unified ranking evaluation (`NDCG/P/R/MAP/MRR/HR`, coverage, pop bias, recall ceiling) |
| `src/ranking/inference.py` | `RankedRecommendationEngine` single-user + vectorized batch integration with Phase 5 |
