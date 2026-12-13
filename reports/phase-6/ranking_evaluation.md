# Phase 6: Learning-to-Rank Evaluation Report

## 1. Leakage-Safe Ranking Dataset Construction

Built by `scripts/build_ranking_dataset.py` using strictly historical interactions and features:

| Split | Query Groups | Candidate Rows | Positives | Label / Sampling Policy | Temporal Window |
| --- | ---: | ---: | ---: | --- | --- |
| `train` (internal `train_base -> train_target`, 75/25) | 316 (with >=1 hit among 5,315 warm users) | 19,287 | 327 | `graded_rating` (`0..3`), <=60 neg/group (`50%` hard / `50%` uniform) | `2000-11-01` -> `2020-12-06` (base->target inside train) |
| `validation` (`train -> validation`) | 6,181 (all warm val users) | 1,236,200 | 428 | Full `K=200` `rrf_weighted_k60` pool untouched | History <= `2020-12-06`; target `val` |
| `test` (`train -> test`) | 4,920 (all warm test users) | 984,000 | 210 | Full `K=200` `rrf_weighted_k60` pool untouched | History <= `2020-12-06`; target `test` |

- **Candidate Recall Upper Bound**: Stage 2 cannot surface items absent from the Stage 1 `K=200` pool (`CandidateRecall@200 = 0.067098` [`504 / 9,180` hits] on Validation; `0.047578` [`259 / 6,332` hits] on Test).

---

## 2. Hyperparameter Tuning Results (Validation Only)

Library audit confirmed `lightgbm`, `xgboost`, and `catboost` are not installed; Phase 6 implemented LightGBM-style histogram GBDT (`HistGradientBoostingClassifier`) and group-aware PyTorch Listwise/Pairwise LTR models (`ListNet` & `Pairwise-NDCG`) with zero new dependencies.

| Trial ID | Family | Fit (s) | Val NDCG@5 | Val NDCG@10 | Val NDCG@20 | Val MAP@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gbdt_d4_lr05_l20`** | HistGBDT (`d=4, lr=0.05, leaf=20`) | 2.65 | **0.006864** | **0.008299** | **0.010383** | **0.006253** | **0.007278** |
| `gbdt_d6_lr05_l30` | HistGBDT (`d=6, lr=0.05, leaf=30`) | 2.64 | 0.006082 | 0.007787 | 0.009627 | 0.005630 | 0.006424 |
| `gbdt_d4_lr03_l50` | HistGBDT (`d=4, lr=0.03, leaf=50`) | 3.08 | 0.006484 | 0.007963 | 0.009837 | 0.006025 | 0.007121 |
| `gbdt_d6_lr03_l50_reg5` | HistGBDT (`d=6, lr=0.03, leaf=50`) | 3.01 | 0.006024 | 0.007569 | 0.009576 | 0.005652 | 0.006355 |
| `neural_pairwise_64_32_lr1e3` | Pairwise-NDCG (`[64,32]`) | 26.18 | 0.005326 | 0.007304 | 0.009645 | 0.004812 | 0.005219 |
| `neural_pairwise_128_64_lr5e4` | Pairwise-NDCG (`[128,64]`) | 27.58 | 0.006479 | 0.008171 | 0.009794 | 0.005694 | 0.006531 |
| `neural_listnet_64_32_lr1e3` | ListNet (`[64,32]`) | 13.35 | 0.007240 | 0.008900 | 0.010906 | 0.006627 | 0.007286 |
| **`neural_listnet_128_64_lr5e4`** | ListNet (`[128,64]`, ep=4) | 24.08 | **0.007722** | **0.008947** | **0.010969** | **0.007146** | **0.008008** |

---

## 3. Validation & Untouched Test Model Comparison

All models re-rank the exact same `K=200` Stage 1 candidate pools.

### A. Validation Split (`6,181` Warm Users)

| Model | NDCG@5 | NDCG@10 | NDCG@20 | MAP@10 | MRR@10 | Recall@10 | HitRate@10 | CatCov@10% | Long-Tail% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_ranker` | 0.004339 | 0.005921 | 0.006923 | 0.004163 | 0.004309 | 0.011541 | 0.012134 | 0.01% | 0.00% |
| `phase5_fusion` | 0.006130 | 0.008664 | 0.009931 | 0.005985 | 0.006766 | 0.016826 | 0.019091 | 14.85% | 41.45% |
| `logistic_pointwise` | 0.006615 | 0.008292 | 0.010139 | 0.006175 | 0.006760 | 0.014565 | 0.016502 | 3.31% | 9.88% |
| `hist_gbdt_ltr` | 0.006864 | 0.008299 | 0.010383 | 0.006253 | 0.007278 | 0.014047 | 0.016179 | 5.07% | 18.37% |
| `neural_ltr` (ListNet) | 0.007722 | 0.008947 | 0.010969 | 0.007146 | 0.008008 | 0.013968 | 0.016017 | 6.09% | 17.96% |
| **`weighted_linear`** | **0.009914** | **0.011241** | **0.012297** | **0.009008** | **0.010460** | **0.017123** | **0.020385** | **20.60%** | **65.40%** |

### B. Untouched Test Split (`4,920` Warm Users)

| Model | NDCG@5 | NDCG@10 | NDCG@20 | MAP@10 | MRR@10 | Recall@10 | HitRate@10 | CatCov@10% | Long-Tail% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_ranker` | 0.002595 | 0.002820 | 0.004310 | 0.002162 | 0.002195 | 0.004878 | 0.005081 | 0.01% | 0.00% |
| `phase5_fusion` | 0.004733 | 0.005792 | 0.006377 | 0.004109 | 0.004387 | **0.011016** | **0.011382** | 12.37% | 40.58% |
| `logistic_pointwise` | 0.004330 | 0.005461 | 0.007278 | 0.004119 | 0.004270 | 0.009722 | 0.010163 | 2.61% | 8.79% |
| **`hist_gbdt_ltr`** | **0.005867** | **0.006419** | **0.007639** | **0.005196** | **0.005437** | 0.010068 | 0.010772 | 4.08% | 16.80% |
| `neural_ltr` (ListNet) | 0.004548 | 0.005686 | 0.007320 | 0.004520 | 0.004655 | 0.009451 | 0.009756 | 4.82% | 16.39% |
| **`weighted_linear`** | **0.006560** | **0.007161** | **0.007635** | **0.006046** | **0.006293** | 0.010447 | 0.010772 | **17.41%** | **63.64%** |

### C. Key Empirical Findings & Generalization Analysis

1. **Best Overall Ranker (`weighted_linear`)**: Outperforms `phase5_fusion` on Validation NDCG@10 (**+29.75%**: `0.011241` vs `0.008664`) and Test NDCG@10 (**+23.64%**: `0.007161` vs `0.005792`), with `+47.1%` Test MAP@10 and `63.64%` long-tail exposure (`17.41%` catalog coverage), by combining content inverse-rank (`0.8`), live user-item content similarity (`0.5`), popularity inverse-rank (`0.4`), and category affinity (`0.35`) without fitting noise on small sample counts.
2. **Best Supervised ML Ranker Generalization (`hist_gbdt_ltr`)**: On untouched Test, shallow regularized `HistGBDT` (`d=4, leaf=20`) outperforms `phase5_fusion` by **+10.84% on NDCG@10** (`0.006419` vs `0.005792`), **+26.46% on MAP@10**, and **+19.80% on NDCG@20** (`0.007639` vs `0.006377`).
3. **Why `neural_ltr` Overfitted Between Val and Test**: Selected strictly on Validation (`0.008947` NDCG@10 vs `0.008299` GBDT), the ~13.5k-parameter `128->64` ListNet MLP dropped to `0.005686` NDCG@10 on Test (`-1.8%` vs Phase 5) while keeping `+14.8% NDCG@20` and `+10.0% MAP@10`. Because the leakage-safe internal `train_base -> train_target` split yields only `316` query groups (`327` positive events), shallow tree ensembles and low-variance linear/calibrated rankers generalize better than multi-layer neural MLPs.

---

## 4. Segment & Cold-Start Evaluation

| Split | Segment | Users | Phase 5 NDCG@10 | HistGBDT NDCG@10 | Neural LTR NDCG@10 | Policy Takeaway |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Val | `high_activity_ge5` | 315 | **0.004841** | 0.004379 | 0.004510 | Long multi-interest histories benefit from diversity (`avg_cats=4.17`) |
| Val | `medium_activity_2_4` | 1,191 | 0.006008 | **0.007775 (+29.4%)** | 0.006031 | HistGBDT excels on `2–4` review users |
| Val | `low_activity_eq1` | 3,730 | 0.010242 | 0.010725 | **0.011484 (+12.1%)** | Strong single-anchor personalization |
| Val | `negative_only` | 945 | **0.007055** | 0.000687 | 0.004084 | Proves cold/negative fallback MUST preserve Phase 5 order |
| Test | `medium_activity_2_4` | 857 | 0.002402 | **0.004783 (+99.2%)** | 0.002662 | HistGBDT nearly doubles medium-user NDCG@10 on Test |
| Test | `low_activity_eq1` | 3,049 | 0.007728 | **0.007952 (+2.9%)** | 0.007482 | HistGBDT consistently improves low-history users on Test |

Because ML rankers degrade on `negative_only` users (all review ratings `< 3.0`), `RankedRecommendationEngine` enforces `cold_start_policy="preserve_phase5"` cleanly preserving Phase 5 popularity ordering for cold-start and fallback users.

---

## 5. End-to-End Inference Performance (`reports/phase-6/performance_benchmark.csv`)

| Mode | Stage | Mean Latency (ms/user) | P95 Latency (ms) | Throughput (users/sec) | Peak Memory / Artifact |
| --- | --- | ---: | ---: | ---: | --- |
| Single-user sequential (`50` users) | Phase 5 Candidate Gen (`K=200`) | 230.14 | 491.79 | 4.35 | — |
| Single-user sequential (`50` users) | Phase 6 Feature Extraction (`40` feats) | **3.89** | 7.28 | 257.0 | — |
| Single-user sequential (`50` users) | Phase 6 Ranker Predict | **2.25** | 10.03 | 444.5 | `0.060 MB` artifact |
| Single-user sequential (`50` users) | **End-to-End Total** | **236.28** | 513.41 | 4.23 | — |
| **Batch End-to-End (`250` users)** | **End-to-End Total** | **15.38** | 15.38 | **65.01** | `380.04 MB` traced peak |
