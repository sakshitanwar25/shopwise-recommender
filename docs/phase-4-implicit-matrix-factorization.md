# Phase 4 (Gate 5) — Implicit Matrix Factorization (HKV ALS)

## 1. Explicit vs. Implicit Feedback

Amazon `All_Beauty` provides explicit 1–5 star review ratings alongside review timestamps. Treating every review equally as positive engagement (`binary`) wrongly marks `90,307` 1-star and 2-star reviews (`18.58%` of training rows) as positive preference. Instead, we formulate implicit preference and confidence directly from positive endorsements.

---

## 2. Preference & Confidence Formulation

Using Gate 2's [`src/features/interaction_matrix.py`](../src/features/interaction_matrix.py) (`preference_threshold = 3.0`, `confidence_scheme = "confidence_weighted"`):

- **Preference $p_{ui}$:**
  $$p_{ui} = \begin{cases} 1 & \text{if } r_{ui} > 0 \\ 0 & \text{otherwise} \end{cases}$$
- **Interaction strength $r_{ui}$:**
  - `rating >= 4.0` → `2.0`; `3.0 <= rating < 4.0` → `0.5`; `rating < 3.0` → `0.0` (excluded).
  - Duplicate positive `(user_id, item_id)` interactions are summed (`max = 10.0`, `mean = 1.854` over `395,498` positive entries).
- **Confidence $c_{ui}$:**
  $$c_{ui} = 1 + \alpha r_{ui}$$
  with unobserved / non-positive entries assigned $p_{ui} = 0$ and $c_{ui} = 1$.

---

## 3. HKV Objective Function & ALS Update Equations

Implemented in `ImplicitMFRecommender` ([`src/recommenders/implicit_mf.py`](../src/recommenders/implicit_mf.py)):

$$J(X, Y) = \sum_{u,i} c_{ui}(p_{ui} - x_u^\top y_i)^2 + \lambda \left(\sum_u \|x_u\|_2^2 + \sum_i \|y_i\|_2^2\right)$$

For each user $u$ (and symmetrically for each item $i$):

$$\left(Y^\top Y + Y^\top (C_u - I) Y + \lambda I\right) x_u = Y^\top C_u p_u$$

---

## 4. Sparse Implementation & Performance Optimizations

Designed for the 2-core CPU Windows environment without materializing dense $448,899 \times 78,488$ matrices:

1. **Zero-degree shortcut:** `deg = 0` entities (`81,903` users, `8,684` items) have $Y^\top C_u p_u = 0$, so $x_u = \mathbf{0}$ with no solve.
2. **Exact Sherman-Morrison for `deg = 1`:** For the `345,816` single-interaction users (`77.04%`) and `31,406` degree-1 items (`40.01%`), precomputing $Z = (F^\top F + \lambda I)^{-1} F^\top$ once per half-step yields the exact update $x_u = \frac{c_{ui}}{1 + (c_{ui}-1) y_i^\top z_i} z_i$ in vectorized NumPy.
3. **Degree-grouped batched solves (`deg = 2..8`):** Batched `np.linalg.solve(lhs, rhs[..., None])[..., 0]` (NumPy 2.x compatible) in `4096`-row chunks.
4. **High-degree solves (`deg > 8`):** Direct $f \times f$ solve per entity (`367` users, `~5K` items).
5. **$O(\text{nnz}\cdot f + (n_u + n_i) f^2)$ exact objective:** Computes the full-matrix objective via $\text{tr}((X^\top X)(Y^\top Y))$ plus sparse observed deltas.

---

## 5. Numerical Validation & Training Workflow

- **Dense Reference Validation ([`tests/test_implicit_mf.py`](../tests/test_implicit_mf.py)):** Verified against an independent naive dense HKV linear-algebra implementation across all degree branches (`0`, `1`, `2..8`, `> 8`), confirming factor and objective parity (`rtol=1e-4, atol=1e-5`) and monotonic objective decay.
- **Training Script ([`scripts/train_implicit_als.py`](../scripts/train_implicit_als.py)):** Trains strictly on `train_interactions.parquet`, logs per-iteration objective/time and memory, and saves `user_factors.npy`, `item_factors.npy`, `config.json`, and `interaction_matrix/` to `data/models/implicit_als/`.

---

## 6. Hyperparameter Tuning & BPR Feasibility

- **ALS Validation Tuning ([`reports/phase-4/als_hyperparameter_tuning.md`](../reports/phase-4/als_hyperparameter_tuning.md)):**
  - Selected configuration: `factors=64`, `regularization=0.1`, `alpha=40.0`, `iterations=15`, `confidence_weighted`, `random_state=42`.
  - Training metrics: `183.16s` fit time, `137.51 MB` artifact footprint, `990.01 MB` peak traced RAM, objective `20,891,509.77 → 19,382,822.54`.
- **BPR Feasibility ([`reports/phase-4/bpr_feasibility.md`](../reports/phase-4/bpr_feasibility.md)):**
  - PyTorch CPU BPR (`scripts/benchmark_bpr.py`) was benchmarked on `50,000` users (`54,277` pairs, `1,000` validation users). Pairwise loss collapsed to `0.0512` by memorizing degree-1 users while trailing HKV ALS on validation (`NDCG@10 = 0.000500–0.001631` vs ALS `0.001649`). Full-scale BPR was rejected in favor of HKV ALS.

---

## 7. Evaluation & Cold-Start Behavior

See [`reports/phase-4/implicit_als_evaluation.md`](../reports/phase-4/implicit_als_evaluation.md) and [`reports/phase-4/cold_start_analysis.md`](../reports/phase-4/cold_start_analysis.md):

- **Validation (`6,181` warm users):** Standalone ALS `NDCG@10 = 0.002151`, `Recall@10 = 0.002854`, `Rec Coverage = 84.71%` (`5,236` positive users); with Popularity fallback `NDCG@10 = 0.003229`, `Rec Coverage = 100.00%`.
- **Test (`4,920` warm users):** Standalone ALS `NDCG@10 = 0.001468` (**+43.8% vs Item-Item CF**), `Precision@10 = 0.000346` (**+70.4%**), `Recall@10 = 0.002919` (**+65.1%**), `Rec Coverage = 83.80%` (`4,123` positive users).
- **Cold-start:** Zero-history and negative-only (`deg=0`) users receive `[]` standalone and delegate cleanly to `fallback_recommender`.

---

## 8. Limitations & Reproduction

- **Limitations:** Cannot score cold-start users or unseen items (`71.7%` of test items) without a content/popularity fallback; concentrates recommendations on `~1.6%–1.7%` of the full catalog.

```bash
# Train selected Implicit ALS model
uv run python scripts/train_implicit_als.py

# Run validation hyperparameter tuning
uv run python scripts/tune_implicit_als.py

# Run BPR feasibility benchmark
uv run python scripts/benchmark_bpr.py

# Run unified validation + test comparison
uv run python scripts/evaluate_collaborative_filtering.py
```
