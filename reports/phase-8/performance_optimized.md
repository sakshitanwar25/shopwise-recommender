# ShopWise API Performance Profile (performance_optimized)

- **Startup Time:** `19.41 s`
- **RSS Memory:** Start `350.1 MB` -> After Load `1263.1 MB` -> End `1062.2 MB`
- **Tracemalloc Peak (10 Inference Requests):** `1.54 MB` (current `0.10 MB`)
- **Samples:** Warm requests `60`, Stage samples `30`, Batch `10 x 25` users

## Component & Endpoint Latencies

| Category | Benchmark | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | RPS | RSS (MB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| startup | `model_service.load_models` | 1 | 19405.13 | 19405.13 | 19405.13 | 19405.13 | 0.00 | 1263.1 | rss_delta_mb=913.0 |
| stage | `history_lookup` | 30 | 0.07 | 0.06 | 0.11 | 0.14 | 13752.01 | 1244.0 | service_internal |
| stage | `source_popularity` | 30 | 3.20 | 0.94 | 11.11 | 12.18 | 312.71 | 1244.0 | service_internal |
| stage | `source_content_based` | 30 | 24.12 | 13.50 | 62.48 | 167.04 | 41.45 | 1244.0 | service_internal |
| stage | `source_item_item_cf` | 30 | 2.56 | 0.99 | 6.74 | 26.63 | 390.07 | 1244.0 | service_internal |
| stage | `source_implicit_als` | 30 | 13.90 | 7.84 | 25.18 | 145.10 | 71.94 | 1244.0 | service_internal |
| stage | `orchestrator_generate` | 30 | 42.95 | 34.76 | 100.23 | 150.04 | 23.29 | 1244.0 | service_internal |
| stage | `feature_extraction` | 30 | 15.14 | 10.38 | 33.78 | 48.38 | 66.03 | 1244.0 | service_internal |
| stage | `ranker_predict` | 30 | 25.50 | 14.45 | 72.21 | 115.69 | 39.22 | 1244.0 | service_internal |
| stage | `engine_recommend_warm` | 30 | 97.32 | 68.34 | 272.10 | 433.33 | 10.28 | 1244.0 | service_internal |
| http | `GET /health` | 50 | 8.71 | 8.09 | 13.38 | 20.29 | 114.79 | 1062.2 |  |
| http | `GET /ready` | 30 | 10.17 | 8.73 | 20.82 | 25.72 | 98.31 | 1062.2 |  |
| http | `GET /recommendations/{user_id} (warm, k=10)` | 60 | 69.43 | 43.46 | 145.69 | 265.43 | 14.40 | 1062.2 | n_users=60 |
| http | `GET /recommendations/{user_id} (cold, k=10)` | 20 | 46.91 | 37.79 | 115.24 | 122.39 | 21.32 | 1062.2 | cold_start |
| http | `POST /recommendations (warm, k=10)` | 30 | 49.27 | 43.44 | 101.16 | 114.40 | 20.30 | 1062.2 |  |
| http | `POST /recommendations/batch (n=25, k=10)` | 10 | 880.38 | 907.93 | 1448.12 | 1649.33 | 1.14 | 1062.2 | per_user_p50_ms=36.32 |
| http | `GET /products/{product_id}` | 40 | 9.98 | 8.41 | 20.51 | 27.03 | 100.19 | 1062.2 | pid=52378386424995 |
| http | `GET /products/{product_id}/similar?method=auto` | 30 | 15.32 | 12.06 | 32.31 | 46.06 | 65.28 | 1062.2 | pid=52378386424995 |
| http | `GET /products/{product_id}/similar?method=content` | 20 | 15.50 | 12.05 | 25.98 | 29.75 | 64.50 | 1062.2 | pid=52378386424995 |

## cProfile Top Cumulative Functions (10 Warm Requests)

```text
168618 function calls (168098 primitive calls) in 4.013 seconds

   Ordered by: cumulative time
   List reduced from 325 to 18 due to restriction <18>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       10    0.015    0.002    4.027    0.403 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\api\services\recommendation_service.py:172(recommend_for_user)
       10    0.005    0.001    3.989    0.399 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\inference.py:201(recommend)
       10    0.051    0.005    2.331    0.233 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\candidate_orchestrator.py:68(generate_for_user)
       10    0.029    0.003    1.652    0.165 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\inference.py:94(rank_candidate_pool)
       10    1.200    0.120    1.579    0.158 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\candidate_merger.py:16(merge_candidates)
       10    0.990    0.099    1.549    0.155 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\feature_extractor.py:371(extract_for_user)
    38174    0.369    0.000    0.369    0.000 {method 'append' of 'list' objects}
       10    0.001    0.000    0.366    0.037 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\content_generator.py:72(generate)
       10    0.002    0.000    0.329    0.033 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\recommenders\content_based.py:247(recommend_batch_with_scores)
        8    0.007    0.001    0.295    0.037 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\retrieval\ann_index.py:82(search_batch)
    20226    0.275    0.000    0.275    0.000 {method 'get' of 'dict' objects}
        8    0.114    0.014    0.208    0.026 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\retrieval\base_index.py:28(filter_rank_candidates)
       10    0.001    0.000    0.179    0.018 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\implicit_als_generator.py:55(generate)
     7145    0.150    0.000    0.150    0.000 {built-in method builtins.sum}
       10    0.130    0.013    0.136    0.014 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\recommenders\implicit_mf.py:370(recommend_batch_with_scores)
       40    0.087    0.002    0.134    0.003 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\base.py:65(filter_and_rank_scored_items)
       10    0.001    0.000    0.110    0.011 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\popularity_generator.py:42(generate)
       80    0.013    0.000    0.083    0.001 {method 'sort' of 'list' objects}
```
