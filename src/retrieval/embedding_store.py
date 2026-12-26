from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


def normalize_vectors(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize 2D float32 vectors, marking non-finite or zero-norm rows."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("Expected non-empty 2D vector array")

    finite_mask = np.all(np.isfinite(arr), axis=1)
    norms = np.linalg.norm(np.where(finite_mask[:, None], arr, 0.0), axis=1)
    valid_mask = finite_mask & (norms > 0.0) & np.isfinite(norms)

    normalized = np.zeros_like(arr, dtype=np.float32)
    if np.any(valid_mask):
        normalized[valid_mask] = arr[valid_mask] / norms[valid_mask, None]
    return np.ascontiguousarray(normalized, dtype=np.float32), valid_mask


class EmbeddingStore:
    """Validated, L2-normalized embedding store preserving stable item_id mappings."""

    def __init__(
        self,
        *,
        item_ids: np.ndarray,
        embeddings: np.ndarray,
        item_categories: Mapping[int, str] | None = None,
        dropped_invalid_count: int = 0,
    ) -> None:
        if len(item_ids) != embeddings.shape[0]:
            raise ValueError("item_ids length must match embeddings row count")
        self.item_ids: np.ndarray = np.ascontiguousarray(item_ids, dtype=np.int64)
        self.embeddings: np.ndarray = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.dropped_invalid_count: int = int(dropped_invalid_count)
        self._item_to_row: dict[int, int] = {
            int(iid): idx for idx, iid in enumerate(self.item_ids.tolist())
        }
        self.item_categories: dict[int, str] = {}
        self.category_items: dict[str, set[int]] = {}
        self.category_rows: dict[str, np.ndarray] = {}
        if item_categories:
            self.set_categories(item_categories)

    @property
    def n_items(self) -> int:
        return int(self.item_ids.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0

    def has_item(self, item_id: int) -> bool:
        return int(item_id) in self._item_to_row

    def row_of(self, item_id: int) -> int | None:
        return self._item_to_row.get(int(item_id))

    def get_vector(self, item_id: int) -> np.ndarray | None:
        row = self._item_to_row.get(int(item_id))
        if row is None:
            return None
        return self.embeddings[row]

    def set_categories(self, item_categories: Mapping[int, str]) -> None:
        cats: dict[int, str] = {}
        cat_items: dict[str, set[int]] = {}
        cat_rows_lists: dict[str, list[int]] = {}
        for raw_iid, raw_cat in item_categories.items():
            iid = int(raw_iid)
            cat = str(raw_cat).strip()
            if not cat or iid not in self._item_to_row:
                continue
            cats[iid] = cat
            cat_items.setdefault(cat, set()).add(iid)
            cat_rows_lists.setdefault(cat, []).append(self._item_to_row[iid])

        self.item_categories = cats
        self.category_items = cat_items
        self.category_rows = {
            cat: np.asarray(sorted(rows), dtype=np.int64)
            for cat, rows in cat_rows_lists.items()
        }

    def rows_for_allowed_items(self, allowed_items: Iterable[int]) -> np.ndarray:
        rows = [
            self._item_to_row[int(iid)]
            for iid in allowed_items
            if int(iid) in self._item_to_row
        ]
        if not rows:
            return np.empty(0, dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    @classmethod
    def from_arrays(
        cls,
        item_ids: np.ndarray | list[int],
        embeddings: np.ndarray,
        *,
        item_categories: Mapping[int, str] | None = None,
    ) -> EmbeddingStore:
        ids_arr = np.asarray(item_ids, dtype=np.int64)
        emb_arr = np.asarray(embeddings, dtype=np.float32)
        if emb_arr.ndim != 2 or emb_arr.shape[0] != ids_arr.shape[0]:
            raise ValueError("Invalid item_ids / embeddings shape mismatch")

        normalized, valid_mask = normalize_vectors(emb_arr)

        # Deduplicate preserving first valid occurrence in deterministic order
        seen_ids: set[int] = set()
        keep_rows: list[int] = []
        dropped = 0
        for row_idx in range(len(ids_arr)):
            if not bool(valid_mask[row_idx]):
                dropped += 1
                continue
            iid = int(ids_arr[row_idx])
            if iid in seen_ids:
                dropped += 1
                continue
            seen_ids.add(iid)
            keep_rows.append(row_idx)

        if dropped > 0:
            logger.warning("Filtered %d invalid, zero-norm, or duplicate item embeddings", dropped)
        keep_idx = np.asarray(keep_rows, dtype=np.int64)
        return cls(
            item_ids=ids_arr[keep_idx],
            embeddings=normalized[keep_idx],
            item_categories=item_categories,
            dropped_invalid_count=dropped,
        )

    @classmethod
    def from_parquet(
        cls,
        embeddings_path: Path,
        *,
        items_path: Path | None = None,
    ) -> EmbeddingStore:
        if not embeddings_path.exists():
            raise FileNotFoundError(f"Embeddings parquet not found: {embeddings_path}")
        df = pl.read_parquet(embeddings_path)
        embedding_cols = [col for col in df.columns if col.startswith("embedding_")]
        if not embedding_cols or "item_id" not in df.columns:
            raise ValueError(f"Invalid embeddings parquet schema in {embeddings_path}")

        item_ids = df["item_id"].to_numpy()
        embeddings = df.select(embedding_cols).to_numpy().astype(np.float32, copy=False)

        categories: dict[int, str] | None = None
        if items_path is not None and items_path.exists():
            items_df = pl.read_parquet(items_path, columns=["item_id", "inferred_category"])
            categories = {
                int(iid): str(cat)
                for iid, cat in zip(
                    items_df["item_id"].to_list(),
                    items_df["inferred_category"].to_list(),
                    strict=True,
                )
                if cat is not None and str(cat).strip()
            }

        return cls.from_arrays(item_ids, embeddings, item_categories=categories)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "item_ids.npy", self.item_ids)
        np.save(directory / "embeddings.npy", self.embeddings)
        meta: dict[str, Any] = {
            "n_items": self.n_items,
            "dim": self.dim,
            "dropped_invalid_count": self.dropped_invalid_count,
            "has_categories": bool(self.item_categories),
        }
        (directory / "store_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.item_categories:
            cat_payload = {str(k): v for k, v in self.item_categories.items()}
            (directory / "item_categories.json").write_text(
                json.dumps(cat_payload),
                encoding="utf-8",
            )

    @classmethod
    def load(cls, directory: Path) -> EmbeddingStore:
        item_ids = np.load(directory / "item_ids.npy")
        embeddings = np.load(directory / "embeddings.npy")
        meta = json.loads((directory / "store_meta.json").read_text(encoding="utf-8"))
        if item_ids.ndim != 1 or embeddings.ndim != 2 or item_ids.shape[0] != embeddings.shape[0]:
            raise ValueError("Loaded EmbeddingStore arrays have inconsistent shapes")
        if int(meta.get("n_items", item_ids.shape[0])) != int(item_ids.shape[0]):
            raise ValueError("Loaded EmbeddingStore item count does not match store_meta.json")
        if int(meta.get("dim", embeddings.shape[1])) != int(embeddings.shape[1]):
            raise ValueError("Loaded EmbeddingStore dimension does not match store_meta.json")
        if len(set(item_ids.tolist())) != len(item_ids):
            raise ValueError("Loaded EmbeddingStore contains duplicate product IDs")
        cat_path = directory / "item_categories.json"
        categories: dict[int, str] | None = None
        if cat_path.exists():
            raw = json.loads(cat_path.read_text(encoding="utf-8"))
            categories = {int(k): str(v) for k, v in raw.items()}
        return cls(
            item_ids=item_ids,
            embeddings=embeddings,
            item_categories=categories,
            dropped_invalid_count=int(meta.get("dropped_invalid_count", 0)),
        )
