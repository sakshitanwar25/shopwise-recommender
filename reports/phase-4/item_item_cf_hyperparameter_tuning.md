# Item-Item CF — Validation Hyperparameter Tuning

All `17` Item-Item CF configurations were evaluated on the identical `6,181` warm validation users using `train_interactions.parquet` only (`test_interactions.parquet` untouched). Full CSV results are stored in `reports/phase-4/item_item_cf_metrics.csv`.

---

## 1. Interaction Weighting Comparison (`cosine`, `top_n=50`, `min_cooc=1`, `shrinkage=0`)

| Weighting | P@10 | R@10 | NDCG@10 | MAP@10 | Rec Coverage | Zero-Rec Users | Retained Edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| `confidence_weighted` | 0.000340 | 0.002158 | 0.001502 | 0.001205 | 59.28% | 2,517 | 93,835 |
| `positive_only` | **0.000356** | **0.002315** | **0.001545** | **0.001214** | 59.28% | 2,517 | 93,835 |
| `binary` | 0.000324 | 0.001945 | 0.001467 | 0.001188 | 73.40% | 1,644 | 115,829 |

- Including negative (`1.0`/`2.0` star) reviews in `binary` increases user coverage (`59.28% -> 73.40%`) but **degrades all ranking metrics** (`NDCG@10` drops from `0.001545` to `0.001467`). Excluding negative ratings (`< 3.0`) is justified.

---

## 2. Similarity Metric & Shrinkage Comparison (`top_n=50`, `min_cooc=1`)

| Weighting | Similarity | Shrinkage | P@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | MAP@10 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `confidence_weighted` | `cosine` | 0 | 0.000453 | 0.001304 | 0.000340 | 0.002158 | 0.001502 | 0.001205 | 0.001514 |
| `confidence_weighted` | `cosine` | 10 | 0.000485 | 0.001636 | 0.000340 | 0.002100 | 0.001731 | 0.001508 | 0.001861 |
| `confidence_weighted` | `cosine` | 50 | 0.000485 | 0.001615 | 0.000356 | 0.002108 | 0.001726 | 0.001500 | 0.001790 |
| `positive_only` | `jaccard` | 0 | 0.000582 | 0.001707 | 0.000421 | 0.002382 | 0.001833 | 0.001522 | 0.001938 |
| `confidence_weighted` | `jaccard` | 0 | 0.000582 | 0.001707 | **0.000437** | 0.002385 | 0.001841 | 0.001521 | 0.001952 |
| **`confidence_weighted`** | **`shrinkage_cooccurrence`** | **10** | **0.000647** | **0.002179** | 0.000421 | **0.002705** | **0.002248** | **0.001968** | **0.002389** |
| `confidence_weighted` | `shrinkage_cooccurrence` | 50 | **0.000647** | **0.002179** | 0.000404 | 0.002693 | 0.002237 | 0.001967 | 0.002373 |

- **Why shrinkage helps dramatically:** In sparse data, unshrunk cosine assigns `similarity = 1.0` to pairs sharing a single user (`cooc = 1`), outranking well-supported pairs. Shrinkage (`cooc / (cooc + 10)`) suppresses noisy single-user coincidences (`0.091` vs `0.333` for 5 shared users), lifting `NDCG@10` by **+49.7%** over unshrunk cosine (`0.001502 -> 0.002248`) and **+22.1%** over Jaccard (`0.001841 -> 0.002248`).

---

## 3. Neighborhood Size, Min Co-occurrence & Score Normalization (`confidence_weighted`, `cosine`)

| `top_n` | `min_cooc` | `shrinkage` | `normalize` | P@10 | R@10 | NDCG@10 | Rec Coverage | Retained Edges |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 20 | 1 | 10 | False | 0.000356 | 0.002149 | 0.001753 | 59.28% | 76,177 |
| 50 | 1 | 10 | False | 0.000340 | 0.002100 | 0.001731 | 59.28% | 93,835 |
| 100 | 1 | 10 | False | 0.000324 | 0.002094 | 0.001720 | 59.28% | 107,677 |
| 200 | 1 | 10 | False | 0.000324 | 0.002094 | 0.001720 | 59.28% | 115,946 |
| 50 | 2 | 0 | False | 0.000291 | 0.001481 | 0.001423 | 18.14% | 4,622 |
| 50 | 3 | 0 | False | 0.000162 | 0.000946 | 0.000927 | 9.59% | 704 |
| 50 | 1 | 10 | True | 0.000275 | 0.001856 | 0.001318 | 59.28% | 93,835 |

- **`min_cooc >= 2`:** Too aggressive for `All_Beauty`; drops retained edges from `93,835` to `4,622` and collapses user coverage from `59.28%` to `18.14%`. Keeping `min_cooc = 1` with `shrinkage = 10.0` preserves coverage while down-weighting weak overlaps.
- **`normalize = True`:** Dividing by `sum(|sim|)` degrades `NDCG@10` (`0.001731 -> 0.001318`) because it erases additive corroboration across multiple history items.
- **`top_n = 50`:** Retains `93,835` edges in `9.77 MB` (`0.22s` fit), balancing memory and recall.

---

## 4. Selected Final Configuration

- `weighting`: `"confidence_weighted"`
- `similarity_metric`: `"shrinkage_cooccurrence"`
- `top_n_neighbors`: `50`
- `min_cooccurrence`: `1`
- `shrinkage`: `10.0`
- `normalize_scores`: `False`
- **Reason:** Achieves the strongest validation `NDCG@10` (`0.002248`), `NDCG@5` (`0.002179`), `Recall@10` (`0.002705`), `MAP@10` (`0.001968`), and `MRR` (`0.002389`) while maintaining `59.28%` collaborative user coverage, `0.22s` fit time, and `9.77 MB` footprint.
