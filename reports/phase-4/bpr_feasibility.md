# BPR Feasibility Benchmark & Implementation Decision

## 1. Objective & Decision

Investigate whether PyTorch CPU **Bayesian Personalized Ranking (BPR-MF)** is practical and adds ranking value over **Hu-Koren-Volinsky (HKV) Implicit ALS** on the ShopWise `All_Beauty` dataset.

**Decision:** **Do not implement full-scale BPR-MF.** Retain **HKV Implicit ALS** as the primary matrix factorization model.

---

## 2. Benchmark Design ([scripts/benchmark_bpr.py](../scripts/benchmark_bpr.py))

- **Bounded Representative Training Subset:** `50,000` active positive training users (`1,000` warm validation users + `49,000` sampled positive training users, `seed = 42`), yielding a `50,000 × 23,566` sparse matrix (`54,277` positive non-zeros).
- **Zero-Leakage Guarantee:** Only `train_interactions.parquet` interactions (`rating >= 3.0`) were included in positive pairs and per-user positive exclusion sets; validation interactions were used strictly for held-out Top-10 evaluation on the `1,000` validation users (`test_interactions.parquet` untouched).
- **Negative Sampling:** Uniform random negative items resampled against each user's known training positives so zero observed positives were sampled as negatives.
- **Loss Function:** $-\frac{1}{|B|}\sum_{(u, i^+, i^-) \in B} \log \sigma(\hat{x}_{ui^+} - \hat{x}_{ui^-}) + \lambda \left(\|x_u\|_2^2 + \|y_{i^+}\|_2^2 + \|y_{i^-}\|_2^2\right)$ optimized with Adam on PyTorch CPU (`torch 2.14.0+cpu`).

---

## 3. Benchmark Results vs. HKV Implicit ALS

Full CSV output: `reports/phase-4/bpr_benchmark.csv`.

| Model | Factors | LR | Reg | Batch Size | Epochs / Iters | Fit Time | Time / Epoch | Loss (`Start → Final`) | Param MB | P@10 | R@10 | NDCG@10 | HR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`ImplicitMFRecommender` (ALS)** | **32** | — | **0.1** | — | **10** | **10.88s** | **0.99s** | `3,108,230 → 2,909,689` | 8.98 | **0.000300** | **0.003000** | **0.001649** | **0.003000** |
| `BPR-MF` | 32 | 0.01 | 1e-4 | 1,024 | 5 | 21.98s | 1.36s | `0.6932 → 0.1185` | 8.98 | 0.000300 | 0.003000 | 0.001018 | 0.003000 |
| `BPR-MF` | 32 | 0.005 | 1e-4 | 1,024 | 10 | 11.87s | 1.18s | `0.6932 → 0.0792` | 8.98 | 0.000200 | 0.002000 | 0.001631 | 0.002000 |
| `BPR-MF` | 32 | 0.01 | 1e-3 | 2,048 | 10 | 7.34s | 0.73s | `0.6932 → 0.0512` | 8.98 | 0.000100 | 0.001000 | 0.000500 | 0.001000 |
| `BPR-MF` | 64 | 0.005 | 1e-4 | 2,048 | 10 | 12.25s | 1.21s | `0.6931 → 0.0722` | 17.96 | 0.000200 | 0.002000 | 0.000622 | 0.002000 |

---

## 4. Technical Analysis & Justification

1. **Compute & Memory Feasibility:** PyTorch CPU BPR runs at `0.73s–1.36s/epoch` on `54,277` pairs (~`5.3s–9.9s/epoch` extrapolated to `395,498` full training pairs, ~`64 MB` parameters at `f=32`), which is computationally runnable.
2. **Insufficient Validation Ranking Signal & Rapid Overfitting:**
   - Every tested BPR configuration **failed to outperform HKV Implicit ALS** on bounded validation (`NDCG@10 = 0.000500–0.001631` vs ALS `0.001649`; `HR@10 = 0.0010–0.0030` vs ALS `0.0030`).
   - Pairwise training loss plunged from `0.6932` (random) to `0.0512–0.1185` within 5–10 epochs without improving validation ranking. Because `77.0%` of active training users have only `1` positive interaction, stochastic pairwise updates easily memorize the user's single observed item against random negatives without global catalog anchoring.
3. **Why HKV Implicit ALS Is Better Suited Here:**
   - Closed-form alternating least squares globally regularizes every factor against all unobserved pairs via $Y^\top Y + \lambda I$, natively incorporates `confidence_weighted` interaction strength ($c_{ui} = 1 + \alpha r_{ui}$), and achieves equal or higher validation metrics in `~10.9s` (`~73s` full-scale) with deterministic convergence and no learning-rate sensitivity.
