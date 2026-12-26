from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.retrieval.embedding_store import EmbeddingStore, normalize_vectors
from src.retrieval.index_config import VectorIndexConfig


def prepare_query_matrix(
    query_vectors: np.ndarray,
    expected_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and L2-normalize 1D or 2D query vectors without crashing on empty/bad queries."""
    arr = np.asarray(query_vectors, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, expected_dim), dtype=np.float32), np.empty(0, dtype=bool)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"Expected query shape (*, {expected_dim}), got {arr.shape}")
    return normalize_vectors(arr)


def filter_rank_candidates(
    candidate_ids: np.ndarray,
    candidate_scores: np.ndarray,
    *,
    k: int,
    exclude_items: set[int] | None = None,
    allowed_items: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Filter candidate (id, score) pairs, deduplicate, and return deterministic Top-K."""
    if k <= 0 or candidate_ids.size == 0:
        return []

    seen: set[int] = set()
    kept: list[tuple[int, float]] = []
    for raw_id, raw_score in zip(candidate_ids.tolist(), candidate_scores.tolist(), strict=True):
        iid = int(raw_id)
        score = float(raw_score)
        if not np.isfinite(score):
            continue
        if allowed_items is not None and iid not in allowed_items:
            continue
        if exclude_items is not None and iid in exclude_items:
            continue
        if iid in seen:
            continue
        seen.add(iid)
        kept.append((iid, score))

    kept.sort(key=lambda pair: (-pair[1], pair[0]))
    return kept[:k]


class BaseVectorIndex(ABC):
    """Common interface for exact and approximate nearest-neighbor vector indexes."""

    def __init__(self, store: EmbeddingStore, config: VectorIndexConfig) -> None:
        self.store = store
        self.config = config

    @property
    def n_items(self) -> int:
        return self.store.n_items

    @property
    def dim(self) -> int:
        return self.store.dim

    @property
    def item_ids(self) -> np.ndarray:
        return self.store.item_ids

    def _resolve_allowed_items(
        self,
        *,
        allowed_items: set[int] | None,
        category: str | None,
    ) -> set[int] | None:
        resolved = allowed_items
        if category is not None:
            cat_set = self.store.category_items.get(category, set())
            resolved = cat_set if resolved is None else (resolved & cat_set)
        return resolved

    @abstractmethod
    def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 10,
        *,
        exclude_items_per_query: Sequence[set[int] | None] | None = None,
        allowed_items: set[int] | None = None,
        category: str | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Search Top-K nearest items per normalized query vector."""

    def search_vector(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        *,
        exclude_items: set[int] | None = None,
        allowed_items: set[int] | None = None,
        category: str | None = None,
    ) -> list[tuple[int, float]]:
        """Search Top-K nearest items for a single query vector."""
        if k <= 0:
            raise ValueError("k must be greater than 0")
        arr = np.asarray(query_vector, dtype=np.float32)
        if arr.size == 0 or self.n_items == 0:
            return []
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"Expected 1D or (1, D) query_vector, got {arr.shape}")

        results = self.search_batch(
            arr,
            k=k,
            exclude_items_per_query=[exclude_items] if exclude_items is not None else None,
            allowed_items=allowed_items,
            category=category,
        )
        return results[0] if results else []

    def similar_items(
        self,
        item_id: int,
        k: int = 10,
        *,
        exclude_self: bool = True,
        allowed_items: set[int] | None = None,
        category: str | None = None,
    ) -> list[tuple[int, float]]:
        """Retrieve Top-K most similar items for an existing product ID."""
        if k <= 0:
            raise ValueError("k must be greater than 0")
        vec = self.store.get_vector(int(item_id))
        if vec is None:
            return []
        exclude = {int(item_id)} if exclude_self else None
        return self.search_vector(
            vec,
            k=k,
            exclude_items=exclude,
            allowed_items=allowed_items,
            category=category,
        )

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist index artifacts and store mappings cleanly to disk."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> BaseVectorIndex:
        """Load persisted index artifacts from disk."""
