from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.features.interaction_matrix import (
    DEFAULT_MIN_POSITIVE_RATING,
    InteractionMatrixData,
    WeightingStrategy,
    build_interaction_matrix,
    compute_interaction_weight,
)

SimilarityMetric = Literal["cosine", "jaccard", "shrinkage_cooccurrence"]
VALID_SIMILARITY_METRICS: tuple[SimilarityMetric, ...] = (
    "cosine",
    "jaccard",
    "shrinkage_cooccurrence",
)


class ItemItemCFRecommender:
    """Sparse Item-Item Collaborative Filtering recommender with Top-N pruning."""

    CONFIG_FILENAME: ClassVar[str] = "config.json"
    SIMILARITY_FILENAME: ClassVar[str] = "similarity_matrix.npz"
    INTERACTION_DIRNAME: ClassVar[str] = "interaction_matrix"

    def __init__(
        self,
        similarity_metric: SimilarityMetric = "cosine",
        top_n_neighbors: int = 50,
        min_cooccurrence: int = 1,
        shrinkage: float = 0.0,
        normalize_scores: bool = False,
        batch_size: int = 256,
    ) -> None:
        if similarity_metric not in VALID_SIMILARITY_METRICS:
            raise ValueError(
                f"Unsupported similarity_metric: {similarity_metric!r}. "
                f"Expected one of {VALID_SIMILARITY_METRICS}."
            )
        if top_n_neighbors <= 0:
            raise ValueError("top_n_neighbors must be greater than 0")
        if min_cooccurrence <= 0:
            raise ValueError("min_cooccurrence must be greater than 0")
        if shrinkage < 0:
            raise ValueError("shrinkage must be non-negative")
        if similarity_metric == "shrinkage_cooccurrence" and shrinkage <= 0:
            raise ValueError(
                "shrinkage must be greater than 0 for 'shrinkage_cooccurrence'"
            )
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self.similarity_metric: SimilarityMetric = similarity_metric
        self.top_n_neighbors = top_n_neighbors
        self.min_cooccurrence = min_cooccurrence
        self.shrinkage = float(shrinkage)
        self.normalize_scores = normalize_scores
        self.batch_size = batch_size

        self.interaction_data: InteractionMatrixData | None = None
        self.similarity_matrix: sp.csr_matrix = sp.csr_matrix(
            (0, 0), dtype=np.float32
        )
        self.fit_duration_seconds: float = 0.0

    @property
    def is_fitted(self) -> bool:
        return self.interaction_data is not None

    @property
    def n_items(self) -> int:
        if self.interaction_data is None:
            return 0
        return self.interaction_data.n_items

    @property
    def n_edges(self) -> int:
        return int(self.similarity_matrix.nnz)

    @property
    def memory_bytes(self) -> int:
        sim_bytes = int(
            self.similarity_matrix.data.nbytes
            + self.similarity_matrix.indices.nbytes
            + self.similarity_matrix.indptr.nbytes
        )
        data_bytes = (
            self.interaction_data.memory_bytes
            if self.interaction_data is not None
            else 0
        )
        return sim_bytes + data_bytes

    def fit(
        self,
        interactions: (
            InteractionMatrixData | pl.DataFrame | Iterable[Mapping[str, object]]
        ),
        weighting: WeightingStrategy = "confidence_weighted",
        min_positive_rating: float = DEFAULT_MIN_POSITIVE_RATING,
    ) -> ItemItemCFRecommender:
        """Fit sparse top-N item-item similarity from training interactions."""
        start_time = time.perf_counter()

        if isinstance(interactions, InteractionMatrixData):
            data = interactions
        else:
            data = build_interaction_matrix(
                interactions,
                weighting=weighting,
                min_positive_rating=min_positive_rating,
            )

        self.interaction_data = data
        self.similarity_matrix = self._compute_pruned_similarity(data.matrix)
        self.fit_duration_seconds = time.perf_counter() - start_time
        return self

    def similar_items(
        self,
        item_id: int,
        k: int = 10,
    ) -> list[int]:
        """Return up to k most similar items sorted by descending similarity."""
        if k <= 0:
            raise ValueError("k must be greater than 0")

        data = self._require_fitted()
        item_idx = data.item_index(int(item_id))
        if item_idx is None:
            return []

        start = int(self.similarity_matrix.indptr[item_idx])
        end = int(self.similarity_matrix.indptr[item_idx + 1])
        if start == end:
            return []

        neighbor_indices = self.similarity_matrix.indices[start:end]
        neighbor_scores = self.similarity_matrix.data[start:end]

        valid_mask = np.isfinite(neighbor_scores) & (neighbor_scores > 0.0)
        if not np.any(valid_mask):
            return []

        valid_indices = neighbor_indices[valid_mask]
        valid_scores = neighbor_scores[valid_mask]
        valid_ids = data.item_ids[valid_indices]

        # Deterministic sort: descending score, ascending item_id tie-breaker.
        order = np.lexsort((valid_ids, -valid_scores))
        top_ids = valid_ids[order[:k]]
        query_id = int(item_id)
        return [int(iid) for iid in top_ids if int(iid) != query_id][:k]

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, object] | None = None,
        history: Iterable[object] | None = None,
    ) -> list[int]:
        """Generate up to k personalized recommendations for a single user."""
        results = self.recommend_with_scores(
            user_id=user_id,
            k=k,
            context=context,
            history=history,
            exclude_seen=True,
            allowed_items=None,
        )
        return [item_id for item_id, _ in results]

    def recommend_with_scores(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, object] | None = None,
        history: Iterable[object] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Generate up to k recommendations paired with CF scores."""
        del context
        if k <= 0:
            raise ValueError("k must be greater than 0")

        data = self._require_fitted()
        normalized_user_id = int(user_id)

        if history is None:
            row_idx = data.user_index(normalized_user_id)
            if row_idx is None:
                return []
            start = int(data.matrix.indptr[row_idx])
            end = int(data.matrix.indptr[row_idx + 1])
            if start == end:
                return []
            cols = data.matrix.indices[start:end]
            vals = data.matrix.data[start:end]
            resolved_history: list[object] = [
                {
                    "item_id": int(data.item_ids[col]),
                    "__preweighted__": float(val),
                }
                for col, val in zip(cols, vals, strict=True)
            ]
        else:
            resolved_history = list(history)

        if not resolved_history:
            return []

        results = self.recommend_batch_with_scores(
            user_histories={normalized_user_id: resolved_history},
            k=k,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )
        return results.get(normalized_user_id, [])

    def recommend_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 10,
    ) -> dict[int, list[int]]:
        """Generate personalized Top-K recommendations for multiple users."""
        scored = self.recommend_batch_with_scores(
            user_histories=user_histories,
            k=k,
            exclude_seen=True,
            allowed_items=None,
        )
        return {
            uid: [iid for iid, _ in items]
            for uid, items in scored.items()
        }

    def recommend_batch_with_scores(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 10,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> dict[int, list[tuple[int, float]]]:
        """Generate Top-K recommendations with CF similarity scores."""
        if k <= 0:
            raise ValueError("k must be greater than 0")

        data = self._require_fitted()
        results: dict[int, list[tuple[int, float]]] = {}
        if not user_histories:
            return results

        ordered_user_ids = [int(uid) for uid in user_histories]
        for uid in ordered_user_ids:
            results[uid] = []

        # Map each user's history into sparse row weights and seen item IDs.
        active_users: list[int] = []
        seen_by_user: dict[int, set[int]] = {}
        row_ptrs: list[int] = [0]
        col_indices: list[int] = []
        row_weights: list[float] = []

        for raw_uid, history_rows in user_histories.items():
            uid = int(raw_uid)
            item_weights, seen_items = self._aggregate_user_history(
                history_rows, data
            )
            seen_by_user[uid] = seen_items
            if not item_weights:
                continue

            active_users.append(uid)
            for col_idx, weight in sorted(item_weights.items()):
                col_indices.append(col_idx)
                row_weights.append(weight)
            row_ptrs.append(len(col_indices))

        if not active_users:
            return results

        user_matrix = sp.csr_matrix(
            (
                np.asarray(row_weights, dtype=np.float32),
                np.asarray(col_indices, dtype=np.int32),
                np.asarray(row_ptrs, dtype=np.int32),
            ),
            shape=(len(active_users), data.n_items),
            dtype=np.float32,
        )

        # Sanitize similarity matrix defensively against any non-finite values.
        sim = self.similarity_matrix
        if not np.all(np.isfinite(sim.data)):
            sim = sim.copy()
            sim.data = np.where(np.isfinite(sim.data), sim.data, 0.0)
            sim.eliminate_zeros()

        if self.normalize_scores:
            user_support = user_matrix.copy()
            user_support.data = np.ones_like(user_support.data)
            sim_abs = sim.copy()
            sim_abs.data = np.abs(sim_abs.data)

        for start in range(0, len(active_users), self.batch_size):
            end = start + self.batch_size
            batch_uids = active_users[start:end]
            u_batch = user_matrix[start:end]

            scores_csr = (u_batch @ sim).tocsr()

            denom_csr: sp.csr_matrix | None = None
            if self.normalize_scores:
                denom_csr = (user_support[start:end] @ sim_abs).tocsr()

            for local_row, uid in enumerate(batch_uids):
                r_start = int(scores_csr.indptr[local_row])
                r_end = int(scores_csr.indptr[local_row + 1])
                if r_start == r_end:
                    continue

                cand_cols = scores_csr.indices[r_start:r_end]
                cand_scores = scores_csr.data[r_start:r_end]

                if denom_csr is not None:
                    d_start = int(denom_csr.indptr[local_row])
                    d_end = int(denom_csr.indptr[local_row + 1])
                    denom_cols = denom_csr.indices[d_start:d_end]
                    denom_vals = denom_csr.data[d_start:d_end]
                    if len(denom_cols) == len(cand_cols) and np.array_equal(
                        denom_cols, cand_cols
                    ):
                        safe_denom = np.where(denom_vals > 0.0, denom_vals, 1.0)
                        cand_scores = cand_scores / safe_denom
                    else:
                        denom_map = dict(
                            zip(denom_cols.tolist(), denom_vals.tolist(), strict=True)
                        )
                        cand_scores = np.array(
                            [
                                s / denom_map[c]
                                if denom_map.get(c, 0.0) > 0.0
                                else s
                                for c, s in zip(
                                    cand_cols.tolist(),
                                    cand_scores.tolist(),
                                    strict=True,
                                )
                            ],
                            dtype=np.float32,
                        )

                cand_ids = data.item_ids[cand_cols]
                seen_items = seen_by_user[uid]

                valid_mask = np.isfinite(cand_scores) & (cand_scores > 0.0)
                if exclude_seen and seen_items:
                    unseen_mask = np.fromiter(
                        (int(iid) not in seen_items for iid in cand_ids),
                        dtype=bool,
                        count=len(cand_ids),
                    )
                    valid_mask = valid_mask & unseen_mask

                if allowed_items is not None:
                    allowed_mask = np.fromiter(
                        (int(iid) in allowed_items for iid in cand_ids),
                        dtype=bool,
                        count=len(cand_ids),
                    )
                    valid_mask = valid_mask & allowed_mask

                if not np.any(valid_mask):
                    continue

                filtered_ids = cand_ids[valid_mask]
                filtered_scores = cand_scores[valid_mask]

                order = np.lexsort((filtered_ids, -filtered_scores))
                top_pos = order[:k]
                results[uid] = [
                    (int(filtered_ids[pos]), float(filtered_scores[pos]))
                    for pos in top_pos
                ]

        return results

    def save(self, output_dir: Path) -> None:
        """Save model configuration, sparse similarity matrix, and mappings."""
        data = self._require_fitted()
        output_dir.mkdir(parents=True, exist_ok=True)

        sp.save_npz(output_dir / self.SIMILARITY_FILENAME, self.similarity_matrix)
        data.save(output_dir / self.INTERACTION_DIRNAME)

        config = {
            "similarity_metric": self.similarity_metric,
            "top_n_neighbors": self.top_n_neighbors,
            "min_cooccurrence": self.min_cooccurrence,
            "shrinkage": self.shrinkage,
            "normalize_scores": self.normalize_scores,
            "batch_size": self.batch_size,
            "fit_duration_seconds": self.fit_duration_seconds,
            "n_items": self.n_items,
            "n_edges": self.n_edges,
        }
        (output_dir / self.CONFIG_FILENAME).write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: Path) -> ItemItemCFRecommender:
        """Load a saved ItemItemCFRecommender artifact."""
        config_path = input_dir / cls.CONFIG_FILENAME
        sim_path = input_dir / cls.SIMILARITY_FILENAME
        interaction_dir = input_dir / cls.INTERACTION_DIRNAME

        for path in (config_path, sim_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing ItemItemCF artifact: {path}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        recommender = cls(
            similarity_metric=config["similarity_metric"],
            top_n_neighbors=int(config["top_n_neighbors"]),
            min_cooccurrence=int(config["min_cooccurrence"]),
            shrinkage=float(config["shrinkage"]),
            normalize_scores=bool(config["normalize_scores"]),
            batch_size=int(config["batch_size"]),
        )
        recommender.interaction_data = InteractionMatrixData.load(interaction_dir)
        recommender.similarity_matrix = sp.load_npz(sim_path).tocsr()
        recommender.similarity_matrix.sort_indices()
        recommender.fit_duration_seconds = float(
            config.get("fit_duration_seconds", 0.0)
        )
        return recommender

    def _compute_pruned_similarity(self, matrix: sp.csr_matrix) -> sp.csr_matrix:
        n_items = matrix.shape[1]
        if n_items == 0 or matrix.nnz == 0:
            return sp.csr_matrix((n_items, n_items), dtype=np.float32)

        # Binary support gives exact overlapping user counts for co-occurrence.
        binary_matrix = matrix.copy()
        binary_matrix.data = np.ones(binary_matrix.nnz, dtype=np.float32)

        cooc = (binary_matrix.T @ binary_matrix).tocoo()
        # Exclude self-similarity and below-threshold co-occurrences early.
        keep_mask = (cooc.row != cooc.col) & (cooc.data >= self.min_cooccurrence)
        if not np.any(keep_mask):
            return sp.csr_matrix((n_items, n_items), dtype=np.float32)

        rows = cooc.row[keep_mask]
        cols = cooc.col[keep_mask]
        cooc_counts = cooc.data[keep_mask].astype(np.float64, copy=False)

        if self.similarity_metric == "cosine":
            weighted_dot = (matrix.T @ matrix).tocsr()
            dots = np.asarray(weighted_dot[rows, cols]).ravel().astype(np.float64)
            norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel()).astype(
                np.float64
            )
            denom = norms[rows] * norms[cols]
            sims = np.divide(
                dots,
                denom,
                out=np.zeros_like(dots),
                where=denom > 0.0,
            )
            if self.shrinkage > 0.0:
                sims = sims * (cooc_counts / (cooc_counts + self.shrinkage))

        elif self.similarity_metric == "jaccard":
            item_degrees = np.asarray(binary_matrix.sum(axis=0)).ravel().astype(
                np.float64
            )
            union = item_degrees[rows] + item_degrees[cols] - cooc_counts
            sims = np.divide(
                cooc_counts,
                union,
                out=np.zeros_like(cooc_counts),
                where=union > 0.0,
            )
            if self.shrinkage > 0.0:
                sims = sims * (cooc_counts / (cooc_counts + self.shrinkage))

        else:  # shrinkage_cooccurrence
            sims = cooc_counts / (cooc_counts + self.shrinkage)

        valid_mask = np.isfinite(sims) & (sims > 0.0)
        if not np.any(valid_mask):
            return sp.csr_matrix((n_items, n_items), dtype=np.float32)

        rows = rows[valid_mask]
        cols = cols[valid_mask]
        sims = sims[valid_mask].astype(np.float32, copy=False)

        # Sort by (row asc, similarity desc, col asc) to prune top-N per item deterministically.
        order = np.lexsort((cols, -sims, rows))
        sorted_rows = rows[order]
        sorted_cols = cols[order]
        sorted_sims = sims[order]

        unique_rows, start_idx, counts = np.unique(
            sorted_rows,
            return_index=True,
            return_counts=True,
        )

        pruned_chunks_rows: list[np.ndarray] = []
        pruned_chunks_cols: list[np.ndarray] = []
        pruned_chunks_sims: list[np.ndarray] = []

        for r_val, s_idx, cnt in zip(
            unique_rows.tolist(),
            start_idx.tolist(),
            counts.tolist(),
            strict=True,
        ):
            take = min(cnt, self.top_n_neighbors)
            end_idx = s_idx + take
            pruned_chunks_rows.append(np.full(take, r_val, dtype=np.int32))
            pruned_chunks_cols.append(sorted_cols[s_idx:end_idx])
            pruned_chunks_sims.append(sorted_sims[s_idx:end_idx])

        final_rows = np.concatenate(pruned_chunks_rows)
        final_cols = np.concatenate(pruned_chunks_cols)
        final_sims = np.concatenate(pruned_chunks_sims)

        pruned = sp.csr_matrix(
            (final_sims, (final_rows, final_cols)),
            shape=(n_items, n_items),
            dtype=np.float32,
        )
        pruned.eliminate_zeros()
        pruned.sort_indices()
        return pruned

    @staticmethod
    def _aggregate_user_history(
        history_rows: Sequence[object],
        data: InteractionMatrixData,
    ) -> tuple[dict[int, float], set[int]]:
        item_weights: dict[int, float] = {}
        seen_items: set[int] = set()

        for row in history_rows:
            if isinstance(row, Mapping):
                if "item_id" not in row or row["item_id"] is None:
                    continue
                item_id = int(row["item_id"])
                seen_items.add(item_id)

                col_idx = data.item_index(item_id)
                if col_idx is None:
                    continue

                if "__preweighted__" in row:
                    weight = float(row["__preweighted__"])
                else:
                    raw_rating = row.get("rating")
                    rating = float(raw_rating) if raw_rating is not None else None
                    event_type = (
                        str(row["event_type"])
                        if row.get("event_type") is not None
                        else "review"
                    )
                    weight = compute_interaction_weight(
                        rating=rating,
                        event_type=event_type,
                        weighting=data.weighting,
                        min_positive_rating=data.min_positive_rating,
                    )
            else:
                item_id = int(row)
                seen_items.add(item_id)
                col_idx = data.item_index(item_id)
                if col_idx is None:
                    continue
                weight = compute_interaction_weight(
                    rating=None,
                    event_type="review",
                    weighting=data.weighting,
                    min_positive_rating=data.min_positive_rating,
                )

            if weight <= 0.0:
                continue

            if data.weighting == "confidence_weighted":
                item_weights[col_idx] = item_weights.get(col_idx, 0.0) + weight
            else:
                item_weights[col_idx] = max(item_weights.get(col_idx, 0.0), weight)

        return item_weights, seen_items

    def _require_fitted(self) -> InteractionMatrixData:
        if self.interaction_data is None:
            raise RuntimeError("ItemItemCFRecommender must be fitted before use.")
        return self.interaction_data
