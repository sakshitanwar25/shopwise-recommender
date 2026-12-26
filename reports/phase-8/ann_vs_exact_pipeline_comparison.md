# Exact vs ANN End-to-End Pipeline Comparison (Phase 5 + Phase 6)

- **Evaluation Users:** `300` warm validation users (`seed=42`)
- **Content Candidate Pool Overlap@200:** `0.8451`
- **Final Top-10 Ranked Overlap:** `0.9997`

| Mode | CB P50 (ms) | Pipeline P50 (ms) | Pipeline P95 (ms) | CandRecall@200 | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_content_pipeline` | 835.770 | 859.444 | 1080.838 | 0.07000 | 0.00233 | 0.02000 | 0.01444 | 0.02000 | 0.01275 |
| `ann_hnsw_pipeline` | 8.832 | 29.526 | 62.264 | 0.07000 | 0.00233 | 0.02000 | 0.01444 | 0.02000 | 0.01275 |
