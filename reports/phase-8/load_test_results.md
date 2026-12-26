# ShopWise API Multi-Concurrency Load Test Results

- **Cache Enabled:** `False` | **Requests/Level:** `60`

| Scenario | Concurrency | Requests | Errors | Error % | RPS | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | CPU % | RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /health` | 1 | 60 | 0 | 0.00% | 143.06 | 6.95 | 4.43 | 8.26 | 59.82 | 59.6% | 1215.4 |
| `GET /recommendations/{user_id} (uncached)` | 1 | 60 | 0 | 0.00% | 6.42 | 155.67 | 79.72 | 489.29 | 1069.09 | 24.8% | 1148.2 |
| `GET /products/{id}/similar?method=content` | 1 | 60 | 0 | 0.00% | 97.04 | 10.26 | 7.85 | 19.85 | 29.27 | 70.8% | 1148.4 |
| `POST /recommendations/batch (n=10)` | 1 | 15 | 0 | 0.00% | 3.61 | 277.02 | 222.38 | 511.90 | 790.36 | 94.7% | 1154.5 |
| `GET /health` | 4 | 60 | 0 | 0.00% | 164.49 | 22.26 | 17.95 | 68.35 | 74.20 | 77.1% | 1154.6 |
| `GET /recommendations/{user_id} (uncached)` | 4 | 60 | 0 | 0.00% | 17.89 | 221.91 | 180.54 | 689.77 | 725.15 | 79.7% | 1156.4 |
| `GET /products/{id}/similar?method=content` | 4 | 60 | 0 | 0.00% | 26.38 | 130.20 | 35.04 | 1188.57 | 1386.93 | 21.3% | 1156.4 |
| `POST /recommendations/batch (n=10)` | 4 | 15 | 0 | 0.00% | 0.51 | 7495.02 | 5433.86 | 14289.59 | 14346.78 | 16.2% | 785.6 |
| `GET /health` | 16 | 60 | 0 | 0.00% | 55.46 | 230.41 | 245.51 | 360.47 | 435.78 | 28.9% | 786.5 |
| `GET /recommendations/{user_id} (uncached)` | 16 | 60 | 0 | 0.00% | 2.94 | 5238.73 | 3283.25 | 13635.19 | 14180.19 | 16.4% | 808.7 |
| `GET /products/{id}/similar?method=content` | 16 | 60 | 0 | 0.00% | 30.78 | 476.65 | 451.35 | 636.22 | 673.71 | 23.2% | 808.2 |
| `POST /recommendations/batch (n=10)` | 16 | 15 | 0 | 0.00% | 0.73 | 19094.79 | 19450.24 | 20295.02 | 20305.48 | 23.8% | 640.3 |
