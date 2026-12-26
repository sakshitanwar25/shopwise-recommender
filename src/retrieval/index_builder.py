from __future__ import annotations

import json
from pathlib import Path

from src.retrieval.ann_index import FaissANNVectorIndex
from src.retrieval.base_index import BaseVectorIndex
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.exact_index import ExactVectorIndex
from src.retrieval.index_config import VectorIndexConfig


def build_vector_index(
    store: EmbeddingStore,
    config: VectorIndexConfig | None = None,
) -> BaseVectorIndex:
    """Build either Exact or FAISS ANN index from a validated EmbeddingStore."""
    resolved = config or VectorIndexConfig(backend="faiss_hnsw")
    if resolved.backend == "exact":
        return ExactVectorIndex(store=store, config=resolved)
    return FaissANNVectorIndex(store=store, config=resolved)


def build_index_from_parquet(
    embeddings_path: Path,
    *,
    items_path: Path | None = None,
    config: VectorIndexConfig | None = None,
) -> BaseVectorIndex:
    """Load precomputed embeddings parquet + optional catalog categories and build index."""
    store = EmbeddingStore.from_parquet(embeddings_path, items_path=items_path)
    return build_vector_index(store=store, config=config)


def load_vector_index(directory: Path) -> BaseVectorIndex:
    """Load a persisted vector index (exact or FAISS) cleanly from disk."""
    cfg_path = directory / "index_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Index configuration not found: {cfg_path}")
    cfg = VectorIndexConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    if cfg.backend == "exact":
        return ExactVectorIndex.load(directory)
    return FaissANNVectorIndex.load(directory)
