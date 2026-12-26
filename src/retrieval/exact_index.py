from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.retrieval.base_index import (
    BaseVectorIndex,
    filter_rank_candidates,
    prepare_query_matrix,
)
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.index_config import VectorIndexConfig


class ExactVectorIndex(BaseVectorIndex):
    """Exact cosine similarity index used as ground-truth baseline and subset fallback."""

    def __init__(
        self,
        store: EmbeddingStore,
        config: VectorIndexConfig | None = None,
    ) -> None:
        resolved_cfg = config or VectorIndexConfig(backend="exact")
        super().__init__(store=store, config=resolved_cfg)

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
        if self.n_items == 0:
            n_q = int(np.asarray(query_vectors).shape[0]) if np.asarray(query_vectors).ndim == 2 else 1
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
        if resolved_allowed is not None:
            if not resolved_allowed:
                return [[] for _ in range(n_queries)]
            target_rows = self.store.rows_for_allowed_items(resolved_allowed)
            if target_rows.size == 0:
                return [[] for _ in range(n_queries)]
            target_embeddings = self.store.embeddings[target_rows]
            target_ids = self.store.item_ids[target_rows]
            row_lookup = {
                int(iid): pos for pos, iid in enumerate(target_ids.tolist())
            }
        else:
            target_embeddings = self.store.embeddings
            target_ids = self.store.item_ids
            row_lookup = self.store._item_to_row

        results: list[list[tuple[int, float]]] = [[] for _ in range(n_queries)]
        valid_positions = np.flatnonzero(valid_mask)
        if valid_positions.size == 0:
            return results

        sim_matrix = norm_queries[valid_positions] @ target_embeddings.T
        n_targets = target_ids.shape[0]

        for row_idx, orig_pos in enumerate(valid_positions.tolist()):
            scores = sim_matrix[row_idx]
            excl = exclude_items_per_query[orig_pos] if exclude_items_per_query is not None else None
            if excl:
                excl_positions = [row_lookup[iid] for iid in excl if iid in row_lookup]
                if excl_positions:
                    scores = scores.copy()
                    scores[excl_positions] = -np.inf

            finite_mask = np.isfinite(scores)
            n_available = int(np.count_nonzero(finite_mask))
            if n_available == 0:
                continue

            take = min(k, n_available)
            if take < n_targets:
                top_pos = np.argpartition(-scores, take - 1)[:take]
            else:
                top_pos = np.flatnonzero(finite_mask)

            results[orig_pos] = filter_rank_candidates(
                target_ids[top_pos],
                scores[top_pos],
                k=k,
                exclude_items=excl,
                allowed_items=None,
            )
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.store.save(directory)
        (directory / "index_config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> ExactVectorIndex:
        store = EmbeddingStore.load(directory)
        cfg_data = json.loads((directory / "index_config.json").read_text(encoding="utf-8"))
        config = VectorIndexConfig.from_dict(cfg_data)
        return cls(store=store, config=config)
