from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import faiss
import numpy as np

from src.observability.tracing import get_active_tracing
from src.retrieval.base_index import (
    BaseVectorIndex,
    filter_rank_candidates,
    prepare_query_matrix,
)
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.index_config import VectorIndexConfig

logger = logging.getLogger(__name__)


class FaissANNVectorIndex(BaseVectorIndex):
    """FAISS ANN retrieval index (HNSW or IVF) over normalized item embeddings."""

    def __init__(
        self,
        store: EmbeddingStore,
        config: VectorIndexConfig | None = None,
        *,
        faiss_index: faiss.Index | None = None,
    ) -> None:
        resolved_cfg = config or VectorIndexConfig(backend="faiss_hnsw")
        if resolved_cfg.backend not in {"faiss_hnsw", "faiss_ivf"}:
            raise ValueError(
                f"FaissANNVectorIndex does not support backend={resolved_cfg.backend}"
            )
        super().__init__(store=store, config=resolved_cfg)
        self._index: faiss.Index | None = faiss_index
        if self._index is not None:
            self._validate_index_alignment(self._index, store, resolved_cfg)
        elif self.n_items > 0:
            self._index = self._build_faiss_index(store.embeddings, resolved_cfg)

    @staticmethod
    def _validate_index_alignment(
        faiss_index: faiss.Index,
        store: EmbeddingStore,
        config: VectorIndexConfig,
    ) -> None:
        if int(faiss_index.d) != store.dim:
            raise ValueError(
                f"FAISS index dimension mismatch: index d={faiss_index.d} vs store dim={store.dim}"
            )
        if int(faiss_index.ntotal) != store.n_items:
            raise ValueError(
                f"FAISS index vector count mismatch: index ntotal={faiss_index.ntotal} vs store n_items={store.n_items}"
            )
        if int(faiss_index.metric_type) != int(faiss.METRIC_INNER_PRODUCT):
            raise ValueError(
                f"FAISS index metric mismatch: expected METRIC_INNER_PRODUCT, got {faiss_index.metric_type}"
            )
        if config.backend == "faiss_hnsw" and not hasattr(faiss_index, "hnsw"):
            raise ValueError("FAISS index type mismatch: expected HNSW index")
        if config.backend == "faiss_ivf" and not hasattr(faiss_index, "nprobe"):
            raise ValueError("FAISS index type mismatch: expected IVF index")

    @staticmethod
    def _build_faiss_index(embeddings: np.ndarray, config: VectorIndexConfig) -> faiss.Index:
        n_rows, dim = embeddings.shape
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)

        if config.backend == "faiss_hnsw":
            index = faiss.IndexHNSWFlat(dim, config.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = config.ef_construction
            index.hnsw.efSearch = config.ef_search
            index.add(vectors)
            return index

        if config.backend == "faiss_ivf":
            nlist = max(1, min(config.ivf_nlist, n_rows))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vectors)
            index.add(vectors)
            index.nprobe = max(1, min(config.ivf_nprobe, nlist))
            return index

        raise ValueError(f"FaissANNVectorIndex does not support backend={config.backend}")

    def _exact_subset_search(
        self,
        query_vec: np.ndarray,
        allowed_items: set[int],
        *,
        k: int,
        exclude_items: set[int] | None,
    ) -> list[tuple[int, float]]:
        target_rows = self.store.rows_for_allowed_items(allowed_items)
        if target_rows.size == 0:
            return []
        target_ids = self.store.item_ids[target_rows]
        scores = self.store.embeddings[target_rows] @ query_vec
        return filter_rank_candidates(
            target_ids,
            scores,
            k=k,
            exclude_items=exclude_items,
            allowed_items=None,
        )

    def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 10,
        *,
        exclude_items_per_query: Sequence[set[int] | None] | None = None,
        allowed_items: set[int] | None = None,
        category: str | None = None,
    ) -> list[list[tuple[int, float]]]:
        if k <= 0:
            raise ValueError("k must be greater than 0")
        if self.n_items == 0 or self._index is None:
            arr = np.asarray(query_vectors)
            n_q = int(arr.shape[0]) if arr.ndim == 2 else (1 if arr.size > 0 else 0)
            return [[] for _ in range(n_q)]

        norm_queries, valid_mask = prepare_query_matrix(query_vectors, self.dim)
        n_queries = norm_queries.shape[0]
        if n_queries == 0:
            return []

        if exclude_items_per_query is not None and len(exclude_items_per_query) != n_queries:
            raise ValueError("exclude_items_per_query length must match query batch size")

        resolved_allowed = self._resolve_allowed_items(
            allowed_items=allowed_items,
            category=category,
        )
        if resolved_allowed is not None and not resolved_allowed:
            return [[] for _ in range(n_queries)]

        results: list[list[tuple[int, float]]] = [[] for _ in range(n_queries)]
        valid_positions = np.flatnonzero(valid_mask)
        if valid_positions.size == 0:
            return results

        # For narrow category/item filters, exact subset search avoids oversampling misses cleanly.
        if (
            resolved_allowed is not None
            and len(resolved_allowed) <= self.config.exact_filter_fallback_threshold
        ):
            for orig_pos in valid_positions.tolist():
                excl = (
                    exclude_items_per_query[orig_pos]
                    if exclude_items_per_query is not None
                    else None
                )
                results[orig_pos] = self._exact_subset_search(
                    norm_queries[orig_pos],
                    resolved_allowed,
                    k=k,
                    exclude_items=excl,
                )
            return results

        max_excl = 0
        if exclude_items_per_query is not None:
            for orig_pos in valid_positions.tolist():
                excl = exclude_items_per_query[orig_pos]
                if excl:
                    max_excl = max(max_excl, len(excl))

        oversample_mult = self.config.oversample_factor if (resolved_allowed is not None or max_excl > 0) else 2
        n_fetch = min(
            self.n_items,
            max(k, min(self.config.max_oversample_k, k * oversample_mult + max_excl)),
        )

        # Pass per-call stateless SearchParametersHNSW so shared self._index stays immutable across threads.
        search_params = None
        if self.config.backend == "faiss_hnsw":
            effective_ef = max(self.config.ef_search, min(n_fetch, 512))
            if effective_ef != self.config.ef_search:
                search_params = faiss.SearchParametersHNSW(efSearch=effective_ef)

        active_tracing = get_active_tracing()
        span_ctx = (
            active_tracing.start_span(
                "retrieval.ann_search",
                attributes={
                    "ann.backend": self.config.backend,
                    "ann.batch_size": int(valid_positions.size),
                    "ann.n_fetch": int(n_fetch),
                    "ann.k": int(k),
                },
            )
            if active_tracing is not None and active_tracing.enabled
            else nullcontext()
        )
        with span_ctx:
            scores_mat, rows_mat = self._index.search(
                norm_queries[valid_positions],
                n_fetch,
                params=search_params,
            )

        for local_idx, orig_pos in enumerate(valid_positions.tolist()):
            raw_rows = rows_mat[local_idx]
            raw_scores = scores_mat[local_idx]
            valid_hits = raw_rows >= 0
            if not np.any(valid_hits):
                continue

            hit_rows = raw_rows[valid_hits]
            hit_scores = raw_scores[valid_hits]
            excl = exclude_items_per_query[orig_pos] if exclude_items_per_query is not None else None

            kept = filter_rank_candidates(
                self.store.item_ids[hit_rows],
                hit_scores,
                k=k,
                exclude_items=excl,
                allowed_items=resolved_allowed,
            )
            if (
                resolved_allowed is not None
                and len(kept) < k
                and len(resolved_allowed) <= self.config.exact_filter_fallback_threshold * 4
            ):
                kept = self._exact_subset_search(
                    norm_queries[orig_pos],
                    resolved_allowed,
                    k=k,
                    exclude_items=excl,
                )
            results[orig_pos] = kept

        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.store.save(directory)
        (directory / "index_config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2),
            encoding="utf-8",
        )
        if self._index is not None:
            # Use in-memory serialization + Path.write_bytes for Windows Unicode path safety.
            serialized = faiss.serialize_index(self._index)
            (directory / "faiss.index").write_bytes(serialized.tobytes())

    @classmethod
    def load(cls, directory: Path) -> FaissANNVectorIndex:
        store = EmbeddingStore.load(directory)
        cfg_data = json.loads((directory / "index_config.json").read_text(encoding="utf-8"))
        config = VectorIndexConfig.from_dict(cfg_data)
        index_path = directory / "faiss.index"
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index binary missing: {index_path}")
        raw_bytes = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
        faiss_index = faiss.deserialize_index(raw_bytes)
        cls._validate_index_alignment(faiss_index, store, config)
        if config.backend == "faiss_hnsw":
            faiss_index.hnsw.efSearch = config.ef_search
        elif config.backend == "faiss_ivf":
            faiss_index.nprobe = config.ivf_nprobe
        return cls(store=store, config=config, faiss_index=faiss_index)
