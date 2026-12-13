# Phase 5: Source Contribution, Overlap & Ablation Analysis

Evaluated on the `6,181` warm validation users (`9,180` relevant held-out validation items) at operating pool size `K = 200` (`top_n = 200` per source, RRF `k = 60`).

---

## 1. Per-Source Contribution to the Merged Pool (`K = 200`)

| Source | Raw Candidates Generated | Appears in Merged Pool | Pool Share (%) | Exclusive to This Source | Exclusive Pool Share (%) | Relevant Hits in Pool | Unique Relevant Hits (Only This Source) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 1,236,200 | 620,615 | 50.20% | 445,775 | 36.06% | **247** | **190** |
| `content_based` | 1,047,200 | 328,252 | 26.55% | 321,289 | 25.99% | 186 | 164 |
| `implicit_als` | 1,047,200 | 429,809 | 34.77% | 217,855 | 17.62% | 145 | 24 |
| `item_item_cf` | 104,597 | 78,285 | 6.33% | 34,403 | 2.78% | 89 | 15 |

### Observations

1. **Complementary Coverage**: `popularity` (`190` unique relevant hits) and `content_based` (`164` unique relevant hits) dominate unique relevance retrieval for almost completely different subsets of items (`190 + 164 = 354` of the `520` total hits come exclusively from one of those two sources!).
2. **Collaborative Niche**: `implicit_als` uniquely supplies `24` relevant hits and `item_item_cf` uniquely supplies `15` relevant hits at `K=200` — proving collaborative filtering surfaces valid items missed by both global popularity and semantic content similarity.

---

## 2. Pairwise Source Overlap (Mean Jaccard@200 Across 6,181 Users)

| Source Pair | Mean Jaccard@200 |
| --- | ---: |
| `popularity` vs `content_based` | 0.00095 |
| `content_based` vs `implicit_als` | 0.00162 |
| `content_based` vs `item_item_cf` | 0.00164 |
| `popularity` vs `item_item_cf` | 0.00284 |
| `item_item_cf` vs `implicit_als` | 0.02682 |
| `popularity` vs `implicit_als` | **0.07686** |

- **`content_based` is nearly orthogonal to every other source** (`Jaccard < 0.0017`), explaining why removing it causes catalog coverage to collapse by 58.8 percentage points.
- **`popularity` and `implicit_als` share the strongest overlap (`0.0769`)**, confirming that HKV implicit matrix factorization in a 93.8%-degree-1 beauty dataset heavily learns popularity-correlated item factors.

---

## 3. Ablation Study (`K = 200`, Equal-Weight RRF `rrf_k = 60`)

| Configuration | Active Sources | Candidate Recall@200 | Micro Recall@200 | Relevant Hits | HitRate@200 | NDCG@10 | RecCov% | CatCov% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_four_sources` | All 4 | 0.065702 | 0.056645 | 520 | 0.079113 | 0.005486 | 100.00% | 69.06% |
| `without_popularity` | CB + IICF + ALS | 0.040372 (-38.5%) | 0.039216 | 360 | 0.052742 | 0.007448 | 84.71% | 77.59% |
| `without_content_based` | Pop + IICF + ALS | 0.052065 (-20.8%) | 0.044553 | 409 | 0.062288 | 0.004796 | 100.00% | **10.31%** |
| `without_item_item_cf` | Pop + CB + ALS | 0.064374 (-2.0%) | 0.052397 | 481 | 0.074745 | 0.004931 | 100.00% | 68.24% |
| **`without_implicit_als`** | **Pop + CB + IICF** | **0.070773 (+7.7%)** | **0.058606** | **538** | **0.082996** | **0.010143** | **100.00%** | 77.22% |
| `popularity_plus_content` | Pop + CB | 0.068489 (+4.2%) | 0.053595 | 492 | 0.076687 | **0.010663** | 100.00% | 76.46% |
| `popularity_plus_als` | Pop + ALS | 0.051343 (-21.9%) | 0.041503 | 381 | 0.059376 | 0.003273 | 100.00% | 4.34% |
| `content_plus_item_item_cf` | CB + IICF | 0.040191 (-38.8%) | 0.038998 | 358 | 0.052742 | 0.008902 | 84.71% | **88.14%** |

### Key Conclusions

1. **Most Valuable Recall Backbone — `popularity`**: Removing it causes the steepest recall drop (`0.065702 -> 0.040372`, -38.5%) and drops user coverage to `84.71%`.
2. **Most Complementary & Diversity-Driving Source — `content_based`**: Removing it slashes catalog coverage from `69.06%` to `10.31%` and loses `111` relevant hits (`520 -> 409`).
3. **Positive Collaborative Lift from Sparse Co-occurrence — `item_item_cf`**: Adding `item_item_cf` on top of `popularity + content_based` lifts Candidate Recall@200 from `0.068489` (`492` hits) to **`0.070773` (`538` hits, +46 relevant hits!)** at only `0.91s` batch cost (`1.02 ms` single-user).
4. **Equal-Weight Dilution by `implicit_als`**: Under equal RRF weights at `K=200`, `implicit_als` (`7.7%` overlap with popularity, weak standalone precision) displaces stronger popularity and content-based tail candidates beyond rank 200, reducing recall (`0.070773 -> 0.065702`).
5. **Recommended Practical Combinations**:
   - **Tight Budget (`K <= 200`, equal/low latency)**: `popularity + content_based + item_item_cf` (`CandidateRecall@200 = 0.070773`, `538` hits, `100%` rec coverage, `77.22%` catalog coverage) — drops the `78.7 ms` single-user ALS overhead while outperforming the unweighted 4-source pool.
   - **Weighted / Large Pool (`K = 500`, full multi-source for Phase 6 LTR)**: Retain all 4 sources with weighted RRF (`popularity=1.2, content_based=1.5, item_item_cf=0.7, implicit_als=0.8` or lower ALS weight), achieving **`CandidateRecall@500 = 0.106739` (`842` hits, `89.99%` catalog coverage)** while preserving ALS scores as ranking features.
