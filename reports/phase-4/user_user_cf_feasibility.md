# User-User Collaborative Filtering — Feasibility Benchmark & Decision

## 1. Decision Summary

**Outcome B — Reject full User-User Collaborative Filtering implementation.**

Query-time sparse User-User CF is computationally slower (`12×–27×` higher latency per user than `ItemItemCFRecommender`) and suffers from severe user-degree sparsity (`93.80%` of training users have only `1` interaction; `79.28%` of warm validation users have `<= 1` positive training interaction). When requiring a meaningful overlap (`min_overlap >= 2`), only `~5.0%` of warm validation users receive recommendations; when allowing `min_overlap = 1`, `deg = 1` users achieve `0.000000` NDCG@10 and trap nearest-neighbor slots with degree-1 clones that contribute no unseen items.

---

## 2. Verified Dataset & User Sparsity Analysis

Measured on `data/processed/train_interactions.parquet`, `data/processed/validation_interactions.parquet`, and the Gate 2 `confidence_weighted` sparse matrix (`data/models/interaction_matrix`):

- **Training split:** `485,976` rows, `485,783` unique `(user_id, item_id)` pairs, `448,899` users, `78,488` items.
- **Active positive matrix (`rating >= 3.0`):** `395,498` non-zeros, `366,996` active users, `69,804` active items (`99.9989%` sparse).
- **All-training user degree:**
  - `deg = 1`: `421,084` (`93.80%`)
  - `deg = 2..5`: `27,370` (`6.10%`)
  - `deg > 5`: `445` (`0.10%`, `max = 108`)
- **Positive-interaction (`>= 3.0`) user degree across all `448,899` training users:**
  - `pos_deg = 0`: `81,903` (`18.25%`)
  - `pos_deg = 1`: `345,816` (`77.04%`)
  - `pos_deg = 2..5`: `20,813` (`4.64%`)
  - `pos_deg > 5`: `367` (`0.08%`, `max = 107`)
- **Warm validation population (`6,181` users) positive-degree breakdown:**
  - `pos_deg = 0`: `945` (`15.29%`)
  - `pos_deg = 1`: `3,955` (`63.99%`)
  - `pos_deg = 2..5`: `1,072` (`17.34%`)
  - `pos_deg > 5`: `209` (`3.38%`, `max = 107`)

### Computational Asymmetry vs. Item-Item CF
- All-pairs dense User-User matrix (`448,899 × 448,899`, `float64`) would require `~1.6 TB` of RAM and `23,582,027` raw co-occurrence pair operations (`312×` larger than Item-Item CF's `75,488` raw pairs).

---

## 3. Query-Time Sparse Benchmark Results

Benchmarked via `scripts/benchmark_user_user_cf.py` on a stratified sample of `300` active warm validation users (`seed = 42`: `150` with `pos_deg = 1`, `100` with `pos_deg = 2..5`, `50` with `pos_deg > 5`). Full CSV: `reports/phase-4/user_user_cf_benchmark.csv`.

| Metric | `min_ov` | `top_n` | `IIF` | Mean Cands | Max Cands | `>= 1` Neighbor | `>= 2` Neighbors | `% With Recs` | Avg (ms) | P50 (ms) | P95 (ms) | Peak Traced MB | NDCG@10 | HR@10 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosine` | 1 | 10 | False | 86.8 | 1,240 | 95.3% | 90.7% | 22.0% | 10.89 | 11.44 | 13.80 | 2.16 | 0.001667 | 1.00% |
| `cosine` | 1 | 20 | False | 86.8 | 1,240 | 95.3% | 90.7% | 33.3% | 12.21 | 11.69 | 23.01 | 2.07 | 0.001920 | 0.67% |
| `cosine` | 1 | 50 | False | 86.8 | 1,240 | 95.3% | 90.7% | 53.0% | 11.28 | 11.42 | 13.67 | 2.07 | 0.003036 | 1.00% |
| `cosine` | 2 | 20 | False | 1.0 | 26 | 18.7% | 14.0% | 18.3% | 10.65 | 7.01 | 32.55 | 2.05 | 0.003558 | 1.33% |
| `cosine` | 3 | 20 | False | 0.2 | 7 | 7.7% | 4.3% | 7.7% | 4.56 | 3.56 | 11.61 | 2.05 | 0.000916 | 0.33% |
| `jaccard` | 1 | 20 | False | 86.8 | 1,240 | 95.3% | 90.7% | 39.7% | 5.68 | 5.10 | 8.14 | 0.08 | 0.003217 | 1.33% |
| `jaccard` | 2 | 20 | False | 1.0 | 26 | 18.7% | 14.0% | 18.3% | 4.29 | 3.57 | 7.68 | 0.04 | 0.003012 | 1.33% |
| `cosine` | 1 | 20 | True | 86.8 | 1,240 | 95.3% | 90.7% | 49.3% | 10.58 | 11.11 | 12.93 | 2.07 | 0.003076 | 1.67% |
| `cosine` | 2 | 20 | True | 1.0 | 26 | 18.7% | 14.0% | 18.3% | 5.22 | 3.52 | 12.17 | 2.05 | 0.003558 | 1.33% |

- **Item-Item CF baseline on the exact same 300 users:** `81.3%` received recommendations at `0.45 ms/user` (`NDCG@10 = 0.001502`, `HR@10 = 0.67%`; recall-oriented precomputed Top-N item matrix takes `9.77 MB` total).

---

## 4. Per-Degree Bucket Breakdown

| User Degree Bucket | Share of Warm Val (`6,181`) | Model / Config | `>= 1` Neighbor | `% With Recs` | Avg Latency | NDCG@10 | HR@10 |
|---|---:|---|---:|---:|---:|---:|---:|
| `pos_deg = 1` (`n=150`) | **63.99%** | UU `cosine ov>=1 N=50` | 92.0% | 44.7% | 12.18 ms | **0.000000** | **0.00%** |
| `pos_deg = 1` (`n=150`) | **63.99%** | UU `cosine ov>=2 N=20` | 0.0% | 0.0% | 3.79 ms | 0.000000 | 0.00% |
| `pos_deg = 1` (`n=150`) | **63.99%** | UU `jaccard ov>=1 N=20` | 92.0% | 29.3% | 5.55 ms | 0.000000 | 0.00% |
| `pos_deg = 1` (`n=150`) | **63.99%** | `ItemItemCF` (`shrinkage_cooc`) | — | **68.0%** | **< 0.5 ms** | — | — |
| `pos_deg = 2..5` (`n=100`) | 17.34% | UU `cosine ov>=1 N=50` | 98.0% | 58.0% | 10.83 ms | 0.003010 | 1.00% |
| `pos_deg = 2..5` (`n=100`) | 17.34% | UU `cosine ov>=2 N=20` | 13.0% | 12.0% | 4.76 ms | 0.004307 | 1.00% |
| `pos_deg = 2..5` (`n=100`) | 17.34% | `ItemItemCF` (`shrinkage_cooc`) | — | **92.0%** | **< 0.5 ms** | — | — |
| `pos_deg > 5` (`n=50`) | 3.38% | UU `cosine ov>=1 N=50` | 100.0% | 68.0% | 11.23 ms | 0.012193 | 4.00% |
| `pos_deg > 5` (`n=50`) | 3.38% | UU `cosine ov>=2 N=20` | 86.0% | 86.0% | 10.23 ms | 0.012732 | 6.00% |
| `pos_deg > 5` (`n=50`) | 3.38% | `ItemItemCF` (`shrinkage_cooc`) | — | **100.0%** | **< 0.5 ms** | — | — |

---

## 5. Technical Justification for Rejecting User-User CF

1. **Insufficient multi-item user overlap:** `79.28%` of warm validation users (`945` `pos_deg=0` + `3,955` `pos_deg=1`) have at most one positive training interaction. Requiring `min_overlap >= 2` yields usable neighbors for `0%` of `deg=1` users and `13%` of `deg=2..5` users (~`5.0%` of all warm validation users).
2. **Degree-1 neighbor trap at `min_overlap = 1`:** Because `94.2%` of active training users (`345,816 / 366,996`) have only one item, cosine similarity assigns `1.0` to degree-1 clones who interacted with that same item and have **zero unseen items** to recommend, starving recommendation coverage (`33.3%` at `N=20`) and producing `0.0%` HitRate@10 on `deg=1` users.
3. **Unfavorable latency and scaling vs. Item-Item CF:** Query-time user similarity requires online `O(nnz)` scans against `448,899` users (`5.7–12.2 ms/query`, `P95` up to `32.6 ms`, growing linearly with total users), compared to `0.043 ms/user` batched (`0.45 ms/user` unbatched) for `ItemItemCFRecommender` over a compact `9.77 MB` precomputed `78,488`-item graph.
4. **Better architectural path:** Item-Item CF captures item-level co-interactions across `59.28%` of warm validation users at `~10–250×` lower latency, while **Implicit Matrix Factorization (Gate 5)** learns low-rank latent user/item representations capable of generalizing beyond exact item-to-item overlap.
