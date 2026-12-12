# Hybrid Recommendation Quality Audit

## 1. Objective

Evaluate the functional behaviour and qualitative recommendation quality of the Hybrid Recommender combining Content-Based V2 and Popularity-Based recommendations.

## 2. Audit Configuration

- Dataset: Amazon Reviews 2023 — All_Beauty
- Recommendation cutoff (K): 10
- Random seed: 42
- Content-based model: all-MiniLM-L6-v2 embeddings
- Popularity fallback: Time-decayed rating-weighted popularity
- Sample size: 5 users

## 3. Candidate User Analysis

| Category | Users |
|---|---:|
| Eligible validation users | 6,181 |
| Users with usable content profiles | 5,236 |
| Users requiring popularity fallback | 945 |
| Users sampled for audit | 5 |

## 4. Recommendation Source Distribution

| Recommendation source | Users |
|---|---:|
| Content only | 3 |
| Popularity only | 2 |
| Content + Popularity | 0 |

## 5. Functional Audit Results

| Test | Result |
|---|---:|
| Users receiving recommendations | 5/5 |
| Users receiving exactly 10 recommendations | 5/5 |
| Total recommendations | 50 |
| Previously seen items recommended | 0 |
| Duplicate recommendations | 0 |

Seen-item exclusion: PASSED.

Duplicate recommendation check: PASSED.

## 6. Qualitative Observations

The content-based recommender produced semantically relevant products for the sampled users:

- Nail chrome powder preferences produced similar nail-art products.
- Rosehip oil preferences produced related skincare oils.
- Brazilian deep-wave closure preferences produced similar hair products.

Users without usable content profiles received general popularity-based recommendations.

The popularity fallback returned identical product lists for the two sampled fallback users, indicating that the current fallback is global rather than personalized.

## 7. Limitations

- Only five users were inspected.
- The audit is a functional and qualitative check, not a statistically representative evaluation.
- The hybrid logic was reproduced inside the audit script rather than invoked through a shared hybrid implementation.
- True zero-history cold-start users are not covered by the temporal evaluation framework.
- The current popularity fallback is not personalized by category or user preference.

## 8. Conclusion

The hybrid recommendation workflow successfully generated ten unique recommendations for each sampled user while excluding previously seen items.

Both content-based recommendation and popularity fallback paths were exercised successfully.

The quantitative hybrid evaluation also improved all six recommendation metrics over Content-Based V2 on both validation and test splits.

Further work should include broader automated testing, true cold-start evaluation, and improved fallback personalization.