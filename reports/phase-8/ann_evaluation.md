# ANN Retrieval vs Exact Cosine Similarity Evaluation

- **Embeddings:** `data\processed\item_embeddings_v2.parquet` (`112,565 x 384` normalized float32)
- **Queries:** `200` weighted user-profile queries with seen-item exclusion (`k=100` ground truth via `ExactVectorIndex`)

| Configuration | Backend | Recall@10 | Recall@20 | Recall@50 | Recall@100 | Mean (ms) | P50 (ms) | P95 (ms) | Build (s) | Reload (s) | RAM Delta (MB) | Disk (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_cosine` | `exact` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 33.417 | 31.498 | 46.855 | 0.00 | 0.72 | 0.0 | 169.8 |
| `faiss_hnsw_m16_ef32` | `faiss_hnsw` | 0.9880 | 0.9868 | 0.9830 | 0.9764 | 4.955 | 4.859 | 6.944 | 73.86 | 2.63 | 179.7 | 350.2 |
| `faiss_hnsw_m16_ef64` | `faiss_hnsw` | 0.9880 | 0.9868 | 0.9830 | 0.9764 | 5.915 | 4.948 | 7.895 | 73.86 | 2.63 | 179.7 | 350.2 |
| `faiss_hnsw_m32_ef32` | `faiss_hnsw` | 0.9940 | 0.9943 | 0.9913 | 0.9870 | 11.214 | 6.039 | 16.166 | 101.66 | 1.67 | 162.8 | 363.9 |
| `faiss_hnsw_m32_ef64` | `faiss_hnsw` | 0.9940 | 0.9943 | 0.9913 | 0.9870 | 7.867 | 5.994 | 15.649 | 101.66 | 1.67 | 162.8 | 363.9 |
| `faiss_hnsw_m32_ef128` | `faiss_hnsw` | 0.9940 | 0.9943 | 0.9913 | 0.9870 | 5.676 | 5.606 | 7.897 | 101.66 | 1.67 | 162.8 | 363.9 |
| `faiss_ivf_n256_p16` | `faiss_ivf` | 0.8870 | 0.8735 | 0.8517 | 0.8347 | 3.938 | 3.840 | 4.757 | 3.86 | 1.22 | 371.6 | 335.9 |
| `faiss_ivf_n256_p32` | `faiss_ivf` | 0.9525 | 0.9470 | 0.9392 | 0.9287 | 6.096 | 5.932 | 7.424 | 3.86 | 1.22 | 371.6 | 335.9 |
