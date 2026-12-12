# Phase 4 (Gate 4) — User-User Collaborative Filtering Feasibility

## 1. Overview

User-User Collaborative Filtering recommends unseen products liked by users with similar historical interaction vectors. In Gate 4, we investigated whether query-time sparse User-User CF is mathematically useful and computationally practical for the ShopWise Amazon `All_Beauty` dataset.

**Final Decision:** **Outcome B — Do not implement full User-User CF** for production or candidate generation on this dataset. Instead, retain Item-Item CF (Gate 3) and proceed to **Implicit Matrix Factorization (Gate 5)**.

---

## 2. Mathematical Design & Query-Time Sparse Strategy

Given the Gate 2 sparse interaction matrix $R \in \mathbb{R}_{\ge 0}^{448,899 \times 78,488}$:

- **Cosine Similarity:** $\text{sim}(u, v) = \frac{R_u \cdot R_v}{\|R_u\|_2 \|R_v\|_2}$ (optionally weighted by Inverse Item Frequency $\text{IIF}(i) = 1 / \log(1 + \text{deg}(i))$ to down-weight blockbuster items).
- **Jaccard Similarity:** $J(u, v) = \frac{|I_u \cap I_v|}{|I_u \cup I_v|}$ on binary positive support $B = (R > 0)$.
- **Query-Time Retrieval (No All-Pairs Materialization):** Rather than building a `448,899 × 448,899` matrix (`~1.6 TB` dense, `23.58M` co-occurrence operations), candidate overlapping users were retrieved per query user via `u_bin @ B.T`, filtered by `min_overlap` and `sim > 0`, pruned to `top_n_neighbors`, and aggregated via `sim_vec @ R` while excluding seen items.

---

## 3. Empirical Findings & Reasons for Rejection

Detailed metrics are recorded in [`reports/phase-4/user_user_cf_feasibility.md`](../reports/phase-4/user_user_cf_feasibility.md) and [`reports/phase-4/user_user_cf_benchmark.csv`](../reports/phase-4/user_user_cf_benchmark.csv).

1. **Extreme User Sparsity:** `93.80%` of training users (`421,084 / 448,899`) have only 1 raw interaction, and `79.28%` of warm validation users (`4,900 / 6,181`) have `<= 1` positive (`>= 3.0`) training interaction (`945` have `0`, `3,955` have `1`).
2. **Insufficient Meaningful Overlap (`min_overlap >= 2`):** At `min_overlap = 2`, `0%` of `deg=1` users and only `13%` of `deg=2..5` users find any valid neighbors (~`5.0%` overall warm validation coverage).
3. **Degree-1 Neighbor Trap (`min_overlap = 1`):** Under `min_overlap = 1`, `deg=1` users share items mostly with other `deg=1` users (`cosine = 1.0`), filling neighbor slots with users who have no unseen items to recommend (`33.3%` overall sample rec rate at `N=20`; `0.000000` NDCG@10 on `deg=1` users).
4. **Latency & Scaling Penalty:** Query-time user similarity took `5.68–12.21 ms/query` (`P95 = 8.14–32.55 ms/query`, `~2.1 MB` peak traced per run) — `12×–27×` slower per query than `ItemItemCFRecommender` (`0.45 ms/user` unbatched, `0.043 ms/user` batched) and scaling linearly with total users (`448,899+`).
5. **Why Item-Item CF & Implicit MF Fit Better:** Items have `56.6%` degree `>= 2` vs `6.2%` for users, allowing `ItemItemCFRecommender` to precompute a compact `9.77 MB` neighbor graph (`59.28%` warm validation coverage), while Implicit ALS (Gate 5) compresses user-item behavior into low-rank latent factors.

---

## 4. Reproduction

```bash
uv run python scripts/benchmark_user_user_cf.py
```
