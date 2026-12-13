# Phase 5: Multi-Source Candidate Generation Architecture

## 1. System Overview

Phase 5 introduces `src/candidate_generation/`, an extensible multi-source retrieval layer built directly atop Phase 2–4 models (`PopularityRecommender`, `ContentBasedRecommender`, `ItemItemCFRecommender`, `ImplicitMFRecommender`) without duplicating fitting or scoring logic.

```text
User Request (user_id, history, context)
    │
    ▼
CandidateGenerationOrchestrator (src/candidate_generation/candidate_orchestrator.py)
    ├── SourceConfig & failure_policy ("isolate" | "fail_fast")
    │
    ├──► PopularityCandidateGenerator   ──► Phase 2 PopularityRecommender (global / category)
    ├──► ContentBasedCandidateGenerator ──► Phase 3 ContentBasedRecommender (MiniLM cosine)
    ├──► ItemItemCFCandidateGenerator   ──► Phase 4 ItemItemCFRecommender (sparse top-N CF)
    └──► ImplicitALSCandidateGenerator  ──► Phase 4 ImplicitMFRecommender (HKV latent scores)
    │
    ▼  (per-source SourceCandidate[item_id, score, rank, source] + SourceExecutionInfo)
merge_candidates() (src/candidate_generation/candidate_merger.py)
    ├── Seen-item & available_items filtering
    ├── Cross-source deduplication preserving ALL sources, source_scores, source_ranks
    └── Score normalization / fusion ("rrf" | "minmax_weighted" | "rank_weighted" | "union")
    │
    ▼  (if < min_candidates_before_fallback & enable_fallback=True)
Popularity Fallback Injection (marked metadata["is_fallback"] = True)
    │
    ▼
CandidateGenerationResult (ranked MergedCandidate pool ready for Phase 6 LTR)
```

---

## 2. Package Layout

| Module | Responsibility |
| --- | --- |
| `src/candidate_generation/schemas.py` | Slot-optimized dataclasses: `SourceCandidate`, `MergedCandidate`, `SourceExecutionInfo`, `CandidateGenerationResult` |
| `src/candidate_generation/config.py` | `SourceConfig`, `CandidatePoolConfig` (validation, `from_dict`, `from_yaml`), strategy/policy constants |
| `src/candidate_generation/base.py` | Abstract `CandidateGenerator` (`generate`, `generate_batch`), ID/k/history sanitization, `filter_and_rank_scored_items` |
| `src/candidate_generation/popularity_generator.py` | `PopularityCandidateGenerator` (global & optional category-inferred priority preserving raw popularity scores) |
| `src/candidate_generation/content_generator.py` | `ContentBasedCandidateGenerator` (`from_embeddings`, clean empty output for zero-positive histories) |
| `src/candidate_generation/item_item_cf_generator.py` | `ItemItemCFCandidateGenerator` (`from_artifact`, explicit history or training-row lookup) |
| `src/candidate_generation/implicit_als_generator.py` | `ImplicitALSCandidateGenerator` (`from_artifact`, strict `include_fallback=False` pure HKV latent scoring) |
| `src/candidate_generation/score_fusion.py` | `normalize_minmax`, `normalize_rank`, `rrf_score` |
| `src/candidate_generation/candidate_merger.py` | `merge_candidates` with provenance retention, filtering, deduplication, deterministic tie-breaking |
| `src/candidate_generation/candidate_orchestrator.py` | `CandidateGenerationOrchestrator` single-user & batch orchestration, telemetry, failure policies, fallback |

### Backward-Compatible Score Hooks in Existing Recommenders

Rather than duplicating model state or reimplementing scoring formulas, Phase 2–4 recommenders gained minimal `recommend_*_with_scores` methods sharing the exact underlying arrays and ranking logic with existing `recommend` / `recommend_batch`:
- `PopularityRecommender.recommend_with_scores(...)`
- `ContentBasedRecommender.recommend_batch_with_scores(...)`
- `ItemItemCFRecommender.recommend_with_scores(...)` & `recommend_batch_with_scores(...)`
- `ImplicitMFRecommender.recommend_batch_with_scores(..., include_fallback=False)`

All existing Phase 1–4 method signatures, return types, and tests remain unchanged.

---

## 3. Provenance Contract & Phase 6 LTR Readiness

Every `MergedCandidate` retains:
- `item_id: int` — deduplicated deterministic item identifier
- `score: float` — fused candidate score under the configured strategy
- `sources: list[str]` — ordered list of all retrieving sources
- `source_scores: dict[str, float]` — unscaled raw score returned by each retrieving source
- `source_ranks: dict[str, int]` — 1-based intra-source rank from each retrieving source
- `metadata: dict[str, Any]` — `source_count`, `fusion_strategy`, optional `inferred_category`, and `is_fallback` flag

These exact fields provide leakage-safe first-stage features for a Phase 6 Learning-to-Rank model (e.g., GBDT / LightGBM ranker over multi-source scores, source overlap counts, and reciprocal ranks).

---

## 4. Failure Policy & Cold-Start Fallback Policy

- **Failure Policy**:
  - `failure_policy="isolate"` (serving default): Any exception inside a candidate generator is logged, recorded in `source_info[name]` (`status="failed"`, `error="ExcType: msg"`), and remaining healthy sources populate the pool.
  - `failure_policy="fail_fast"` (evaluation/debugging): Re-raises source exceptions immediately so broken pipelines cannot silently degrade offline metrics.
- **Cold-Start & Insufficient-Candidate Policy**:
  - Personalized sources (`content_based`, `item_item_cf`, `implicit_als`) return `[]` rather than inventing scores when history is empty, contains only `< 3.0` negative interactions, or consists of unknown items/inactive factors.
  - When merged candidates fall below `min_candidates_before_fallback` (default `1`) and `enable_fallback=True`, the orchestrator invokes `fallback_generator` (defaulting to `popularity`), marks added items with `metadata["is_fallback"] = True`, sets `used_fallback=True` and `fallback_source`, and orders fallback candidates strictly below any existing personalized candidates.
