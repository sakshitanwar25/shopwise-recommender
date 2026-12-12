# Implicit ALS — Final Evaluation Report

## 1. Model Configuration & Artifact

- **Implementation:** `ImplicitMFRecommender` ([`src/recommenders/implicit_mf.py`](../../src/recommenders/implicit_mf.py))
- **Training script:** [`scripts/train_implicit_als.py`](../../scripts/train_implicit_als.py)
- **Saved artifact:** `data/models/implicit_als/` (`137.51 MB` footprint; `user_factors = (448,899, 64)`, `item_factors = (78,488, 64)`)
- **Selected hyperparameters (validation-tuned):** `factors=64`, `regularization=0.1`, `alpha=40.0`, `iterations=15`, `random_state=42`, `preference_threshold=3.0`, `confidence_scheme="confidence_weighted"`.
- **Training performance:** `183.16s` total fit time (`10.79s–15.01s/iter`), `990.01 MB` peak traced memory, objective converged monotonically from `20,891,509.77` (Iter 1) to `19,382,822.54` (Iter 15).

---

## 2. User Population Breakdown

| Split | Total Users | Warm Users Evaluated | Cold-Start Excluded | Positive-History Users (Active ALS Factors) | Negative-Only Users (Fallback Triggered) |
|---|---:|---:|---:|---:|---:|
| **Validation** | 97,964 | 6,181 | 91,783 | 5,236 (84.71%) | 945 (15.29%) |
| **Test** | 98,164 | 4,920 | 93,244 | 4,123 (83.80%) | 797 (16.20%) |

---

## 3. Standalone ALS vs. ALS + Popularity Fallback Results

### Validation (`6,181` Warm Users)

| Model | P@5 | R@5 | NDCG@5 | HR@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | HR@10 | Rec Cov | `% < 10` Recs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `implicit_als` (standalone) | 0.000615 | 0.002579 | 0.002082 | 0.003074 | 0.000356 | 0.002854 | 0.002151 | 0.001834 | 0.002187 | 0.003559 | 84.71% | 15.29% |
| `implicit_als_with_pop_fallback` | 0.000841 | 0.003711 | 0.002857 | 0.004206 | 0.000566 | 0.004876 | 0.003229 | 0.002626 | 0.002992 | 0.005663 | 100.00% | 0.00% |

### Held-Out Test (`4,920` Warm Users)

| Model | P@5 | R@5 | NDCG@5 | HR@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | HR@10 | Rec Cov | `% < 10` Recs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `implicit_als` (standalone) | 0.000407 | 0.002033 | 0.001163 | 0.002033 | 0.000346 | 0.002919 | 0.001468 | 0.000997 | 0.001056 | 0.003455 | 83.80% | 16.20% |
| `implicit_als_with_pop_fallback` | 0.000569 | 0.002846 | 0.001675 | 0.002846 | 0.000427 | 0.003732 | 0.001980 | 0.001410 | 0.001469 | 0.004268 | 100.00% | 0.00% |

---

## 4. Key Findings

- **Latent generalization across time:** On the held-out Test split (where only `28.27%` of test items appeared in training), standalone `ImplicitMFRecommender` covers `83.80%` of warm users (`4,123 / 4,920`) and outperforms standalone `ItemItemCFRecommender` (`58.19%` coverage) by **+70.4% Precision@10** (`0.000346` vs `0.000203`), **+65.1% Recall@10** (`0.002919` vs `0.001768`), and **+43.8% NDCG@10** (`0.001468` vs `0.001021`).
- **Low catalog spread & popularity tilt:** Pure Implicit ALS concentrates recommendations on `1,922` validation items (`1.71%` full catalog) and `1,804` test items (`1.60%` full catalog), whereas Content-Based V2 spans `28,803` (`25.59%`) and `24,743` (`21.98%`) items.
- **Latency:** `0.62 ms/user` on validation (`3.81s` total) and `0.73 ms/user` on test (`3.59s` total).
