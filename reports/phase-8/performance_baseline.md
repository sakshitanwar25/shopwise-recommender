# ShopWise API Performance Profile (performance_baseline)

- **Startup Time:** `14.63 s`
- **RSS Memory:** Start `346.2 MB` -> After Load `1303.0 MB` -> End `788.4 MB`
- **Tracemalloc Peak (10 Inference Requests):** `330.75 MB` (current `0.09 MB`)
- **Samples:** Warm requests `60`, Stage samples `30`, Batch `10 x 25` users

## Component & Endpoint Latencies

| Category | Benchmark | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | RPS | RSS (MB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| startup | `model_service.load_models` | 1 | 14632.21 | 14632.21 | 14632.21 | 14632.21 | 0.00 | 1303.0 | rss_delta_mb=956.8 |
| stage | `history_lookup` | 30 | 0.11 | 0.08 | 0.25 | 0.32 | 9258.40 | 775.0 | service_internal |
| stage | `source_popularity` | 30 | 0.93 | 0.91 | 1.19 | 1.23 | 1078.92 | 775.0 | service_internal |
| stage | `source_content_based` | 30 | 330.47 | 359.56 | 432.51 | 874.92 | 3.03 | 775.0 | service_internal |
| stage | `source_item_item_cf` | 30 | 1.05 | 0.82 | 1.84 | 6.70 | 952.47 | 775.0 | service_internal |
| stage | `source_implicit_als` | 30 | 88.22 | 92.36 | 111.92 | 124.62 | 11.34 | 775.0 | service_internal |
| stage | `orchestrator_generate` | 30 | 397.13 | 456.62 | 543.08 | 550.14 | 2.52 | 775.0 | service_internal |
| stage | `feature_extraction` | 30 | 7.14 | 6.62 | 9.05 | 24.78 | 140.06 | 775.0 | service_internal |
| stage | `ranker_predict` | 30 | 1.80 | 1.60 | 2.87 | 4.87 | 554.22 | 775.0 | service_internal |
| stage | `engine_recommend_warm` | 30 | 422.68 | 478.35 | 548.51 | 730.05 | 2.37 | 775.0 | service_internal |
| http | `GET /health` | 50 | 8.94 | 6.72 | 19.91 | 26.31 | 111.89 | 788.4 |  |
| http | `GET /ready` | 30 | 7.59 | 6.14 | 13.86 | 23.84 | 131.82 | 788.4 |  |
| http | `GET /recommendations/{user_id} (warm, k=10)` | 60 | 463.39 | 493.73 | 659.90 | 939.20 | 2.16 | 788.4 | n_users=60 |
| http | `GET /recommendations/{user_id} (cold, k=10)` | 20 | 85.14 | 70.49 | 99.95 | 298.20 | 11.74 | 788.4 | cold_start |
| http | `POST /recommendations (warm, k=10)` | 30 | 452.12 | 501.29 | 614.14 | 658.16 | 2.21 | 788.4 |  |
| http | `POST /recommendations/batch (n=25, k=10)` | 10 | 1107.26 | 991.75 | 1650.69 | 1884.72 | 0.90 | 788.4 | per_user_p50_ms=39.67 |
| http | `GET /products/{product_id}` | 40 | 8.57 | 7.90 | 11.25 | 22.43 | 116.75 | 788.4 | pid=52378386424995 |
| http | `GET /products/{product_id}/similar?method=auto` | 30 | 15.44 | 8.75 | 60.15 | 91.51 | 64.76 | 788.4 | pid=52378386424995 |
| http | `GET /products/{product_id}/similar?method=content` | 20 | 42.45 | 40.47 | 49.18 | 60.11 | 23.56 | 788.4 | pid=52378386424995 |

## cProfile Top Cumulative Functions (10 Warm Requests)

```text
162922 function calls (162402 primitive calls) in 15.063 seconds

   Ordered by: cumulative time
   List reduced from 298 to 18 due to restriction <18>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       10    0.015    0.002   15.078    1.508 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\api\services\recommendation_service.py:109(recommend_for_user)
       10    0.005    0.000   15.035    1.504 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\inference.py:201(recommend)
       10    0.044    0.004   13.519    1.352 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\candidate_orchestrator.py:68(generate_for_user)
       10    0.345    0.035    8.414    0.841 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\implicit_als_generator.py:55(generate)
       10    6.299    0.630    8.026    0.803 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\recommenders\implicit_mf.py:308(recommend_batch_with_scores)
       10    0.001    0.000    3.335    0.333 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\content_generator.py:72(generate)
       10    3.270    0.327    3.293    0.329 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\recommenders\content_based.py:220(recommend_batch_with_scores)
        9    1.655    0.184    1.655    0.184 {method 'tolist' of 'numpy.ndarray' objects}
       10    1.203    0.120    1.591    0.159 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\candidate_merger.py:16(merge_candidates)
       10    0.034    0.003    1.511    0.151 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\inference.py:94(rank_candidate_pool)
       10    0.917    0.092    1.435    0.144 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\ranking\feature_extractor.py:371(extract_for_user)
    35512    0.364    0.000    0.364    0.000 {method 'append' of 'list' objects}
    21521    0.254    0.000    0.254    0.000 {method 'get' of 'dict' objects}
     7470    0.147    0.000    0.147    0.000 {built-in method builtins.sum}
       40    0.087    0.002    0.139    0.003 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\base.py:65(filter_and_rank_scored_items)
       10    0.001    0.000    0.080    0.008 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\src\candidate_generation\popularity_generator.py:42(generate)
       71    0.002    0.000    0.062    0.001 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\.venv\Lib\site-packages\numpy\_core\fromnumeric.py:86(_wrapreduction_any_all)
       29    0.000    0.000    0.061    0.002 C:\Users\Sakshi\OneDrive\图片\Screenshots\shopwise-recommender\.venv\Lib\site-packages\numpy\_core\fromnumeric.py:2586(all)
```
