# Implicit ALS — Validation Hyperparameter Tuning Report

## 1. Search Strategy & Protocol

- **Script:** [`scripts/tune_implicit_als.py`](../../scripts/tune_implicit_als.py)
- **Full CSV Results:** [`reports/phase-4/als_tuning_metrics.csv`](./als_tuning_metrics.csv)
- **Dataset:** Trained strictly on `data/processed/train_interactions.parquet` (`485,976` rows; `448,899 × 78,488` matrix, `366,996` active positive users, `69,804` active positive items). Evaluated on the `6,181` warm validation users (`test_interactions.parquet` untouched).
- **Controlled Staged Search (10 Trials):**
  1. Latent factors: `16, 32, 64` (at `reg=0.1, alpha=40.0, iterations=10`)
  2. Regularization: `0.01, 0.1, 1.0` (at best `factors`, `alpha=40.0, iterations=10`)
  3. Confidence scaling `alpha`: `10.0, 20.0, 40.0` (at best `factors, reg`, `iterations=10`)
  4. Training iterations: `5, 10, 15` (at best `factors, reg, alpha`)
  5. Weighting scheme check: `confidence_weighted` vs. `positive_only` (at selected params)

---

## 2. Validation Results Table (`6,181` Warm Users)

| Stage | Scheme | Factors | Reg | Alpha | Iters | Fit Time | Final Objective | Peak Traced MB | P@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | MAP@10 | Unique Items | Rec Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `factors` | `confidence_weighted` | 16 | 0.10 | 40 | 10 | 48.1s | 23,752,558 | 248.8 | 0.000388 | 0.001318 | 0.000243 | 0.002427 | 0.001471 | 0.001166 | 687 | 84.71% |
| `factors` | `confidence_weighted` | 32 | 0.10 | 40 | 10 | 64.9s | 21,764,668 | 490.2 | 0.000388 | 0.001147 | 0.000356 | 0.002934 | 0.001585 | 0.001132 | 1,107 | 84.71% |
| `factors` | `confidence_weighted` | 64 | 0.10 | 40 | 10 | 133.4s | 19,401,993 | 990.0 | 0.000550 | 0.001796 | 0.000356 | 0.002983 | 0.002013 | 0.001629 | 1,728 | 84.71% |
| `reg` | `confidence_weighted` | 64 | 0.01 | 40 | 10 | 144.8s | 19,381,080 | 990.0 | 0.000550 | 0.001796 | 0.000356 | 0.002983 | 0.002013 | 0.001629 | 1,726 | 84.71% |
| `reg` | `confidence_weighted` | 64 | 1.00 | 40 | 10 | 131.5s | 19,524,224 | 990.0 | 0.000550 | 0.001759 | 0.000356 | 0.002983 | 0.001972 | 0.001587 | 1,749 | 84.71% |
| `alpha` | `confidence_weighted` | 64 | 0.10 | 10 | 10 | 132.8s | 6,118,860 | 990.0 | 0.000518 | 0.001485 | 0.000324 | 0.002579 | 0.001656 | 0.001293 | 1,074 | 84.71% |
| `alpha` | `confidence_weighted` | 64 | 0.10 | 20 | 10 | 162.9s | 10,978,883 | 990.0 | 0.000550 | 0.001763 | 0.000356 | 0.002902 | 0.001941 | 0.001551 | 1,375 | 84.71% |
| `iterations` | `confidence_weighted` | 64 | 0.10 | 40 | 5 | 62.1s | 19,448,181 | 990.0 | 0.000388 | 0.001198 | 0.000259 | 0.002156 | 0.001375 | 0.001058 | 1,555 | 84.71% |
| **`iterations`** | **`confidence_weighted`** | **64** | **0.10** | **40** | **15** | **189.1s** | **19,382,823** | **990.0** | **0.000615** | **0.002082** | **0.000356** | 0.002854 | **0.002151** | **0.001834** | **1,922** | **84.71%** |
| `scheme` | `positive_only` | 64 | 0.10 | 40 | 15 | 203.2s | 11,785,882 | 990.0 | 0.000550 | 0.001778 | **0.000404** | **0.003114** | 0.002053 | 0.001637 | 1,495 | 84.71% |

---

## 3. Parameter Sensitivity & Selection Rationale

1. **Latent Factors (`16 → 32 → 64`):** Higher capacity improved validation `NDCG@10` substantially (`0.001471 → 0.001585 → 0.002013`, **+36.8%** from 16 to 64) and expanded catalog diversity (`687 → 1,728` unique recommended items) while staying under `1 GB` peak traced memory (`137.51 MB` persisted model).
2. **Regularization (`0.01, 0.1, 1.0`):** `0.01` and `0.1` achieved identical validation ranking metrics (`0.002013` NDCG@10), whereas `1.0` slightly over-smoothed (`0.001972`). `0.1` was chosen for numerical stability without degrading ranking.
3. **Confidence Scaling (`alpha = 10, 20, 40`):** Higher confidence contrast against unobserved zeros improved every metric (`NDCG@10`: `0.001656 → 0.001941 → 0.002013`; unique items: `1,074 → 1,728`).
4. **Iterations (`5, 10, 15`):** Increasing iterations from `5` to `15` improved `NDCG@10` from `0.001375` to `0.002151` (**+56.4%**) and `NDCG@5` from `0.001198` to `0.002082` (**+73.8%**), with smooth objective convergence (`20,891,510 → 19,382,823`).
5. **Weighting Scheme (`confidence_weighted` vs. `positive_only`):** `confidence_weighted` outperformed `positive_only` on `NDCG@10` (`0.002151` vs `0.002053`), `NDCG@5` (`0.002082` vs `0.001778`), `MAP@10` (`0.001834` vs `0.001637`), `MRR` (`0.002187` vs `0.001870`), and catalog diversity (`1,922` vs `1,495` items), while `positive_only` had slightly higher `Recall@10` (`0.003114` vs `0.002854`).

**Selected Final Configuration:** `confidence_weighted`, `factors=64`, `regularization=0.1`, `alpha=40.0`, `iterations=15`, `random_state=42`.
