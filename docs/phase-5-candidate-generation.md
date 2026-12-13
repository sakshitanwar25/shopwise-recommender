# Phase 5: Multi-Source Candidate Generation

## 1. Objective & Design Principles

Phase 5 builds the Stage-1 **Multi-Source Candidate Generation System** for ShopWise Recommender (`Amazon Reviews 2023 — All_Beauty`). Because different retrieval paradigms capture fundamentally different signals (head popularity vs. semantic product embeddings vs. sparse item co-occurrence vs. latent implicit factorization), no single retriever maximizes candidate recall across the `112,565`-item catalog.

Phase 5 orchestrates all four independent recommenders from Phases 2–4, merges and deduplicates their candidate pools with zero provenance loss, applies configurable score fusion, handles cold-start and edge cases explicitly, and prepares feature-rich candidate pools for Phase 6 ranking.

---

## 2. Candidate Generators

1. **`PopularityCandidateGenerator`** (`popularity`)
   - Reuses `PopularityRecommender` (time-decayed event-weighted scores fit strictly on `train`).
   - Supports global ranking, category-context priority (`infer_category_from_history` configurable), seen-item exclusion, and `allowed_items` inventory filtering.
   - Preserves original global/category popularity scores without overwriting or retraining.

2. **`ContentBasedCandidateGenerator`** (`content_based`)
   - Reuses `ContentBasedRecommender` (`112,565 x 384` L2-normalized `all-MiniLM-L6-v2` embeddings).
   - Computes cosine similarities between a recency- and rating-weighted positive user profile (`rating >= 3.0`) and all item embeddings.
   - Returns `[]` cleanly when a user has empty, negative-only, or malformed history (never injecting arbitrary catalog head items as fake content matches).

3. **`ItemItemCFCandidateGenerator`** (`item_item_cf`)
   - Reuses the fitted `data/models/item_item_cf` sparse artifact (shrinkage-adjusted co-occurrence similarity, top-50 neighbors, `78,488 x 78,488` sparse CSR with `93,835` edges).
   - Supports loading once via `from_artifact(...)` and querying either explicit history or stored training interactions.

4. **`ImplicitALSCandidateGenerator`** (`implicit_als`)
   - Reuses the fitted `data/models/implicit_als` HKV Weighted Implicit ALS artifact (`factors=64, reg=0.1, alpha=40.0, iterations=15`).
   - Enforces `include_fallback=False` during candidate retrieval so inactive (`deg=0`, `81,903` users) and unknown users explicitly yield `[]`, preventing hidden fallback masking and keeping source attribution exact.

---

## 3. Score Normalization & Fusion Strategies

Because raw popularity scores (`10^3`), cosine similarities (`[-1, 1]`), shrinkage CF scores, and HKV dot products live on incompatible scales, `src/candidate_generation/score_fusion.py` and `candidate_merger.py` implement four merging strategies:

1. **Reciprocal Rank Fusion (`rrf`)**:
   $$\text{RRF}(i) = \sum_{s \in S(i)} \frac{w_s}{k_{\text{rrf}} + \text{rank}_s(i)}, \quad k_{\text{rrf}} = 60$$
   Rank-based, scale-invariant, emphasizes cross-source agreement while preserving strong head/tail balance.
2. **Weighted Min-Max Normalization (`minmax_weighted`)**:
   Normalizes each source's raw finite scores to `[0, 1]` before weighted summation (`constant -> 1.0` so single-candidate sources retain weighted contribution).
3. **Weighted Rank Normalization (`rank_weighted`)**:
   Converts 1-based intra-source ranks to `(N - rank + 1) / N` in `(0, 1]` before weighted summation.
4. **Max-Rank Union (`union`)**:
   Takes `max_s (w_s * norm_rank_s(i))`, behaving similarly to round-robin interleaved multi-source union.

All four strategies keep raw `source_scores` and `source_ranks` untouched in `MergedCandidate`.

---

## 4. Validation Evaluation Summary (`6,181` Warm Users, `91,783` Cold Users)

Full metrics are saved in `reports/phase-5/` and analyzed in [candidate_generation_evaluation.md](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/reports/phase-5/candidate_generation_evaluation.md) and [source_contribution_and_ablation.md](file:///C:/Users/Sakshi/OneDrive/图片/Screenshots/shopwise-recommender/reports/phase-5/source_contribution_and_ablation.md).

### Key Empirical Results

| Setup (`K = 200` / `K = 500`) | Candidate Recall@200 | Candidate Recall@500 | Hits@200 | Hits@500 | Catalog Coverage | Rec Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single Source (`popularity`) | 0.057286 | 0.081628 | 382 | 550 | 0.18% (@200) / 0.45% (@500) | 100.00% |
| Best Single Ranking Source (`content_based`) | 0.037282 | 0.056452 | 303 | 481 | 87.87% (@200) / 96.14% (@500) | 84.71% |
| 3-Source RRF (`popularity + content_based + item_item_cf`, equal) | **0.070773** | — | **538** | — | 77.22% (@200) | 100.00% |
| 4-Source Weighted RRF (`rrf_weighted_k60`) | 0.067098 | **0.106739** | 504 | **842** | 77.12% (@200) / **89.99% (@500)** | 100.00% |

- **Multi-Source Retrieval Gain**: Merging independent sources improves Candidate Recall@500 from `0.081628` (best individual source) to **`0.106739` (+30.8% relative lift; 842 vs 550 relevant items retrieved)** and expands catalog coverage from `0.45%` to **`89.99%`**.
- **Source Complementarity**: `content_based` and `popularity` overlap by only `Jaccard@200 = 0.00095`, supplying `164` and `190` unique relevant items respectively at `K=200`. Collaborative filtering (`implicit_als` + `item_item_cf`) supplies `39` additional unique relevant items (`24` ALS + `15` Item-Item CF).
- **Ablation Insight**: Under equal RRF weights at `K=200`, `implicit_als` slightly dilutes top-200 precision (`0.065702` vs `0.070773` without ALS) because of its `7.69%` overlap with popularity; weighting sources (`rrf_weighted_k60`) or expanding the candidate pool to `K=500` resolves this while keeping ALS features for Phase 6 LTR.
- **Cold-Start & Segment Results**: Across all `91,783` zero-history validation users, Popularity fallback achieves `100%` coverage and `8.455%` Candidate Recall@200 (`7,880 / 94,927` relevant items). Warm users with 1 positive review still achieve `7.044%` recall and `64.52%` catalog coverage.

---

## 5. Limitations

1. **Full-Catalog Dense Dot Product Latency**: `ContentBasedCandidateGenerator` scores `112,565 x 384` embeddings via dense matrix multiplication (~`268 ms` single-user vs amortized in batch at `17.68 ms/user` orchestrator total). Moving to an ANN index (HNSW/FAISS) will be valuable for real-time Phase 7 API serving.
2. **Pre-Ranker Score Order**: Multi-source fusion heuristics (`RRF`, min-max) are unsupervised combinations and are not yet optimized for click/conversion objectives; supervised Learning-to-Rank in Phase 6 will directly consume `source_scores` and `source_ranks`.
3. **Graph & Training-Rating Sparsity**: `ItemItemCF` caps around `18.2` candidates per warm user (`59.28%` coverage), and `945` negative-only warm users (`ratings < 3.0`) receive fallback popularity rather than negative-feedback modeling.

---

## 6. Reproduction Commands

```bash
# Run full unit & integration test suite and lint checks
uv run ruff check src tests scripts
uv run pytest -v

# Generate multi-source candidates for a single user
uv run python -m scripts.generate_candidates --user-id 0 --max-candidates 50 --fusion-strategy rrf

# Run full validation evaluation (sources, fusions at K=50/100/200/500, contributions, ablation, cold-start)
uv run python -u -m scripts.evaluate_candidate_generation

# Run uninstrumented latency, throughput, and traced memory benchmark
uv run python -m scripts.benchmark_candidate_generation
```
