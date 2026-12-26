# Phase 8 ANN Retrieval Architecture (`src/retrieval/`)

## 1. Problem Statement
In Phase 7, `ContentBasedRecommender` (`src/recommenders/content_based.py`) performed exact matrix multiplication across the entire `112,565 x 384` float32 embedding catalog per query (`P50 = 359.56 ms` inside `source_content_based`, `P50 = 40.47 ms` for `/products/{id}/similar?method=content`). Profiling also revealed two root causes:
1. Full-catalog scan (`argpartition` + boolean masking across all 112,565 items) on every query.
2. Column-major NumPy layout returned from Polars column selection causing suboptimal BLAS traversal.

---

## 2. Backend Selection & Design Rationale
We evaluated exact normalized inner-product cosine retrieval (`ExactVectorIndex`) against `faiss-cpu` (`1.16.1`, native Python 3.13 Windows wheel) HNSW (`faiss.IndexHNSWFlat`) and IVF (`faiss.IndexIVFFlat`) variants:

| Backend | Recall@10 | Recall@20 | Recall@50 | Recall@100 | Mean (ms) | P50 (ms) | P95 (ms) | Build (s) | Reload (s) | Disk (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_cosine` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 33.417 | 31.498 | 46.855 | 0.00 | 0.72 | 169.8 |
| `faiss_hnsw_m16_ef32` | 0.9880 | 0.9868 | 0.9830 | 0.9764 | 4.955 | 4.859 | 6.944 | 73.86 | 2.63 | 350.2 |
| `faiss_hnsw_m32_ef128` | 0.9940 | 0.9943 | 0.9913 | 0.9870 | 5.676 | 5.606 | 7.897 | 101.66 | 1.67 | 363.9 |
| `faiss_ivf_n256_p32` | 0.9525 | 0.9470 | 0.9392 | 0.9287 | 6.096 | 5.932 | 7.424 | 3.86 | 1.22 | 335.9 |

**Production Choice:** `faiss_hnsw` (`M=32`, `efConstruction=128`, `efSearch=128`), persisted at `data/models/ann_index/` (`112,565 x 384`, `363.92 MB` on disk, `1.67 s` reload time, `Recall@10 = 0.9940`, `P50 = 5.606 ms`).

---

## 3. Package Structure (`src/retrieval/`)
- `index_config.py`: Immutable `VectorIndexConfig` dataclass with parameter validation.
- `embedding_store.py`: `EmbeddingStore` & `normalize_vectors()` — filters non-finite (`NaN`/`Inf`), zero-norm, and duplicate item IDs, applies L2 unit normalization, preserves exact `item_id <-> dense_row` mappings (`item_ids.npy`), and attaches catalog `inferred_category` sets without duplicating arrays during inference.
- `base_index.py`: Abstract `BaseVectorIndex` enforcing deterministic `-score, item_id` tie-breaking, duplicate suppression, seen-item exclusion, category/allowed-item filtering, and safe empty/zero/non-finite query guards.
- `exact_index.py`: Exact cosine retrieval baseline (`ExactVectorIndex`) supporting direct subset slicing when category filters are active.
- `ann_index.py`: `FaissANNVectorIndex` supporting `IndexHNSWFlat` and `IndexIVFFlat` with adaptive oversampling (`oversample_factor`) for seen-item exclusion, exact subset fallback for small category filters (`<= exact_filter_fallback_threshold`), and Windows Unicode-safe persistence via `faiss.serialize_index()` + `Path.write_bytes()`.
- `index_builder.py`: Unified `build_vector_index`, `build_index_from_parquet`, and `load_vector_index` factories.

---

## 4. Pipeline Integration & Rebuilding
- `ContentBasedRecommender.from_vector_index(vector_index)` shares `vector_index.store` embeddings by reference, avoiding a second 172 MB embedding array in memory for `RankingFeatureExtractor`.
- `ModelService` loads `data/models/ann_index` automatically at startup when `SHOPWISE_USE_ANN_INDEX=true` and `index_config.json` exists, and falls back to exact `ContentBasedRecommender` if disabled or absent.
- Rebuild CLI:
  ```bash
  uv run python scripts/build_ann_index.py --backend faiss_hnsw --hnsw-m 32 --ef-construction 128 --ef-search 128 --output-dir data/models/ann_index
  ```
