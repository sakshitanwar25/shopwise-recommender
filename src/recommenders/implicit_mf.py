from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.features.interaction_matrix import (
    DEFAULT_MIN_POSITIVE_RATING,
    VALID_WEIGHTING_STRATEGIES,
    InteractionMatrixData,
    WeightingStrategy,
    build_interaction_matrix,
)


class ImplicitMFRecommender:
    """
    Hu-Koren-Volinsky Weighted Implicit-Feedback Alternating Least Squares (ALS).

    Objective:
        J(X, Y) = sum_{u,i} c_{ui} (p_{ui} - x_u^T y_i)^2
                  + lambda * (||X||_F^2 + ||Y||_F^2)

    where for positive observed interactions (r_{ui} > 0):
        p_{ui} = 1,  c_{ui} = 1 + alpha * r_{ui}
    and for unobserved / non-positive pairs:
        p_{ui} = 0,  c_{ui} = 1.
    """

    CONFIG_FILENAME: ClassVar[str] = "config.json"
    USER_FACTORS_FILENAME: ClassVar[str] = "user_factors.npy"
    ITEM_FACTORS_FILENAME: ClassVar[str] = "item_factors.npy"
    INTERACTION_DIRNAME: ClassVar[str] = "interaction_matrix"

    def __init__(
        self,
        factors: int = 32,
        regularization: float = 0.1,
        alpha: float = 40.0,
        iterations: int = 15,
        random_state: int = 42,
        preference_threshold: float = DEFAULT_MIN_POSITIVE_RATING,
        confidence_scheme: WeightingStrategy = "confidence_weighted",
        batch_size: int = 256,
        init_std: float = 0.01,
        fallback_recommender: Any | None = None,
    ) -> None:
        if factors <= 0:
            raise ValueError("factors must be greater than 0")
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if iterations <= 0:
            raise ValueError("iterations must be greater than 0")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        if init_std <= 0:
            raise ValueError("init_std must be greater than 0")
        if confidence_scheme not in VALID_WEIGHTING_STRATEGIES:
            raise ValueError(
                f"Unsupported confidence_scheme: {confidence_scheme!r}. "
                f"Expected one of {VALID_WEIGHTING_STRATEGIES}."
            )

        self.factors = int(factors)
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.random_state = int(random_state)
        self.preference_threshold = float(preference_threshold)
        self.confidence_scheme: WeightingStrategy = confidence_scheme
        self.batch_size = int(batch_size)
        self.init_std = float(init_std)
        self.fallback_recommender = fallback_recommender

        self.interaction_data: InteractionMatrixData | None = None
        self.user_factors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.item_factors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._active_user_mask: np.ndarray = np.empty(0, dtype=bool)
        self._active_item_mask: np.ndarray = np.empty(0, dtype=bool)
        self.objective_history: list[float] = []
        self.iteration_durations: list[float] = []
        self.fit_duration_seconds: float = 0.0

        self._trusted_immutable: bool = False
        self._cached_active_item_indices: np.ndarray | None = None
        self._cached_active_item_factors: np.ndarray | None = None
        self._cached_active_item_ids: np.ndarray | None = None
        self._cached_active_col_lookup: dict[int, int] | None = None
        self._cached_factors_identity: tuple[int, int] | None = None

    def _invalidate_inference_cache(self) -> None:
        self._trusted_immutable = False
        self._cached_active_item_indices = None
        self._cached_active_item_factors = None
        self._cached_active_item_ids = None
        self._cached_active_col_lookup = None
        self._cached_factors_identity = None

    def _ensure_active_item_cache(
        self,
        data: InteractionMatrixData,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, int]]:
        identity = (id(self.item_factors), int(self.item_factors.shape[0]))
        if (
            self._cached_active_item_indices is not None
            and self._cached_active_item_factors is not None
            and self._cached_active_item_ids is not None
            and self._cached_active_col_lookup is not None
            and self._cached_factors_identity == identity
        ):
            return (
                self._cached_active_item_indices,
                self._cached_active_item_factors,
                self._cached_active_item_ids,
                self._cached_active_col_lookup,
            )

        active_indices = np.flatnonzero(self._active_item_mask)
        active_factors = np.ascontiguousarray(self.item_factors[active_indices], dtype=np.float32)
        active_ids = np.ascontiguousarray(data.item_ids[active_indices], dtype=np.int64)
        col_lookup = {
            int(col): pos for pos, col in enumerate(active_indices.tolist())
        }
        self._cached_active_item_indices = active_indices
        self._cached_active_item_factors = active_factors
        self._cached_active_item_ids = active_ids
        self._cached_active_col_lookup = col_lookup
        self._cached_factors_identity = identity
        return active_indices, active_factors, active_ids, col_lookup

    def validate_and_cache_inference_state(self) -> ImplicitMFRecommender:
        """Validate latent factors once, lock arrays read-only, and prebuild active item lookup."""
        data = self._require_fitted()
        if not (
            np.all(np.isfinite(self.user_factors))
            and np.all(np.isfinite(self.item_factors))
        ):
            raise FloatingPointError("Non-finite latent factors detected.")
        self._ensure_active_item_cache(data)
        self.user_factors.setflags(write=False)
        self.item_factors.setflags(write=False)
        self._trusted_immutable = True
        return self

    @property
    def is_fitted(self) -> bool:
        return self.interaction_data is not None

    @property
    def n_active_users(self) -> int:
        return int(np.count_nonzero(self._active_user_mask))

    @property
    def n_active_items(self) -> int:
        return int(np.count_nonzero(self._active_item_mask))

    @property
    def memory_bytes(self) -> int:
        factor_bytes = int(self.user_factors.nbytes + self.item_factors.nbytes)
        data_bytes = (
            self.interaction_data.memory_bytes
            if self.interaction_data is not None
            else 0
        )
        return factor_bytes + data_bytes

    def fit(
        self,
        interactions: (
            InteractionMatrixData | pl.DataFrame | Iterable[Mapping[str, object]]
        ),
        compute_loss: bool = True,
    ) -> ImplicitMFRecommender:
        """Fit HKV Implicit ALS on training interactions only."""
        fit_start = time.perf_counter()
        self._invalidate_inference_cache()

        if isinstance(interactions, InteractionMatrixData):
            data = interactions
        else:
            data = build_interaction_matrix(
                interactions,
                weighting=self.confidence_scheme,
                min_positive_rating=self.preference_threshold,
            )

        user_item_csr = data.matrix.tocsr()
        user_item_csr.sort_indices()
        item_user_csr = user_item_csr.T.tocsr()
        item_user_csr.sort_indices()

        n_users, n_items = user_item_csr.shape
        user_degrees = np.diff(user_item_csr.indptr)
        item_degrees = np.diff(item_user_csr.indptr)
        active_users = user_degrees > 0
        active_items = item_degrees > 0

        rng = np.random.default_rng(self.random_state)
        user_factors = np.zeros((n_users, self.factors), dtype=np.float32)
        item_factors = np.zeros((n_items, self.factors), dtype=np.float32)

        if np.any(active_users):
            user_factors[active_users] = rng.normal(
                0.0,
                self.init_std,
                size=(int(np.count_nonzero(active_users)), self.factors),
            ).astype(np.float32)
        if np.any(active_items):
            item_factors[active_items] = rng.normal(
                0.0,
                self.init_std,
                size=(int(np.count_nonzero(active_items)), self.factors),
            ).astype(np.float32)

        objective_history: list[float] = []
        iteration_durations: list[float] = []

        for _ in range(self.iterations):
            iter_start = time.perf_counter()

            if n_users > 0 and n_items > 0 and user_item_csr.nnz > 0:
                user_factors = self._solve_als_half_step(
                    interaction_csr=user_item_csr,
                    fixed_factors=item_factors,
                    alpha=self.alpha,
                    regularization=self.regularization,
                )
                item_factors = self._solve_als_half_step(
                    interaction_csr=item_user_csr,
                    fixed_factors=user_factors,
                    alpha=self.alpha,
                    regularization=self.regularization,
                )

            if not (np.all(np.isfinite(user_factors)) and np.all(np.isfinite(item_factors))):
                raise FloatingPointError("Non-finite values encountered during ALS fit.")

            iteration_durations.append(time.perf_counter() - iter_start)
            if compute_loss:
                objective_history.append(
                    self._compute_objective_from_factors(
                        user_item_csr=user_item_csr,
                        user_factors=user_factors,
                        item_factors=item_factors,
                        alpha=self.alpha,
                        regularization=self.regularization,
                    )
                )

        self.interaction_data = data
        self.user_factors = user_factors
        self.item_factors = item_factors
        self._active_user_mask = active_users
        self._active_item_mask = active_items
        self.objective_history = objective_history
        self.iteration_durations = iteration_durations
        self.fit_duration_seconds = time.perf_counter() - fit_start
        return self

    def compute_objective(self) -> float:
        """Evaluate the exact HKV objective on the fitted training matrix."""
        data = self._require_fitted()
        return self._compute_objective_from_factors(
            user_item_csr=data.matrix,
            user_factors=self.user_factors,
            item_factors=self.item_factors,
            alpha=self.alpha,
            regularization=self.regularization,
        )

    def similar_items(self, item_id: int, k: int = 10) -> list[int]:
        """Return up to k similar items by latent factor cosine similarity."""
        if k <= 0:
            raise ValueError("k must be greater than 0")

        data = self._require_fitted()
        item_idx = data.item_index(int(item_id))
        if item_idx is None or not self._active_item_mask[item_idx]:
            return []

        if not np.all(np.isfinite(self.item_factors)):
            raise FloatingPointError("Non-finite item factors detected.")

        target = self.item_factors[item_idx].astype(np.float64)
        target_norm = float(np.linalg.norm(target))
        if target_norm == 0.0:
            return []

        norms = np.linalg.norm(self.item_factors.astype(np.float64), axis=1)
        valid_mask = self._active_item_mask & (norms > 0.0)
        valid_mask[item_idx] = False
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            return []

        dots = self.item_factors[valid_indices].astype(np.float64) @ target
        sims = dots / (norms[valid_indices] * target_norm)
        pos_mask = np.isfinite(sims) & (sims > 0.0)
        if not np.any(pos_mask):
            return []

        cand_ids = data.item_ids[valid_indices[pos_mask]]
        cand_sims = sims[pos_mask]
        order = np.lexsort((cand_ids, -cand_sims))
        return [int(iid) for iid in cand_ids[order[:k]]]

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, object] | None = None,
        history: Iterable[object] | None = None,
    ) -> list[int]:
        """Generate Top-K recommendations for a single user."""
        if k <= 0:
            raise ValueError("k must be greater than 0")

        self._require_fitted()
        normalized_user_id = int(user_id)
        history_list = list(history) if history is not None else None

        contexts = (
            {normalized_user_id: context}
            if context is not None
            else None
        )
        batch_input = {
            normalized_user_id: (
                history_list if history_list is not None else []
            )
        }
        results = self.recommend_batch(
            user_histories=batch_input,
            k=k,
            contexts=contexts,
            use_training_history_when_empty=(history_list is None),
        )
        return results.get(normalized_user_id, [])

    def recommend_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 10,
        contexts: Mapping[int, Mapping[str, object]] | None = None,
        use_training_history_when_empty: bool = False,
    ) -> dict[int, list[int]]:
        """Generate Top-K recommendations for multiple users in batches."""
        scored = self.recommend_batch_with_scores(
            user_histories=user_histories,
            k=k,
            contexts=contexts,
            use_training_history_when_empty=use_training_history_when_empty,
            exclude_seen=True,
            allowed_items=None,
            include_fallback=True,
        )
        return {
            uid: [iid for iid, _ in items]
            for uid, items in scored.items()
        }

    def recommend_batch_with_scores(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 10,
        contexts: Mapping[int, Mapping[str, object]] | None = None,
        use_training_history_when_empty: bool = False,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
        include_fallback: bool = False,
    ) -> dict[int, list[tuple[int, float]]]:
        """Generate Top-K ALS recommendations paired with raw preference scores."""
        if k <= 0:
            raise ValueError("k must be greater than 0")

        data = self._require_fitted()
        results: dict[int, list[tuple[int, float]]] = {}
        if not user_histories:
            return results

        if (
            not self._trusted_immutable
            or self.user_factors.flags.writeable
            or self.item_factors.flags.writeable
        ) and not (
            np.all(np.isfinite(self.user_factors))
            and np.all(np.isfinite(self.item_factors))
        ):
            raise FloatingPointError("Non-finite latent factors detected.")

        ordered_users = [int(uid) for uid in user_histories]
        for uid in ordered_users:
            results[uid] = []

        # Partition users into trained-factor ALS users vs fallback users.
        als_user_ids: list[int] = []
        als_user_rows: list[int] = []
        fallback_users: list[int] = []
        seen_by_user: dict[int, set[int]] = {}
        raw_history_by_user: dict[int, Sequence[object]] = {}

        for raw_uid, hist_rows in user_histories.items():
            uid = int(raw_uid)
            raw_history_by_user[uid] = hist_rows

            if use_training_history_when_empty and len(hist_rows) == 0:
                seen_items = data.user_seen_items(uid)
            else:
                seen_items = self._extract_seen_items(hist_rows)
            seen_by_user[uid] = seen_items

            u_idx = data.user_index(uid)
            if (
                u_idx is not None
                and self._active_user_mask[u_idx]
                and np.any(self.user_factors[u_idx] != 0.0)
            ):
                als_user_ids.append(uid)
                als_user_rows.append(u_idx)
            else:
                fallback_users.append(uid)

        if als_user_ids:
            if allowed_items is None:
                (
                    active_item_indices,
                    active_item_factors,
                    active_item_ids,
                    active_col_lookup,
                ) = self._ensure_active_item_cache(data)
            else:
                if len(allowed_items) <= data.n_items // 2:
                    cand_cols = sorted(
                        {
                            col
                            for iid in allowed_items
                            if (col := data.item_index(int(iid))) is not None
                            and self._active_item_mask[col]
                        }
                    )
                    active_item_indices = np.asarray(cand_cols, dtype=np.int64)
                else:
                    allowed_mask = np.fromiter(
                        (int(iid) in allowed_items for iid in data.item_ids),
                        dtype=bool,
                        count=data.n_items,
                    )
                    active_item_indices = np.flatnonzero(
                        self._active_item_mask & allowed_mask
                    )
                active_item_factors = self.item_factors[active_item_indices]
                active_item_ids = data.item_ids[active_item_indices]
                active_col_lookup = {
                    int(col): pos for pos, col in enumerate(active_item_indices.tolist())
                }

            if active_item_indices.size > 0:
                for start in range(0, len(als_user_ids), self.batch_size):
                    end = start + self.batch_size
                    batch_uids = als_user_ids[start:end]
                    batch_rows = als_user_rows[start:end]

                    u_vecs = self.user_factors[batch_rows]
                    scores_mat = u_vecs @ active_item_factors.T

                    for local_row, uid in enumerate(batch_uids):
                        scores = scores_mat[local_row].copy()
                        seen_items = seen_by_user[uid]

                        if exclude_seen and seen_items:
                            for iid in seen_items:
                                col = data.item_index(iid)
                                if col is not None:
                                    pos = active_col_lookup.get(col)
                                    if pos is not None:
                                        scores[pos] = -np.inf

                        finite_mask = np.isfinite(scores)
                        n_available = int(np.count_nonzero(finite_mask))
                        if n_available == 0:
                            continue

                        take = min(k, n_available)
                        if take < len(scores):
                            top_pos = np.argpartition(-scores, take - 1)[:take]
                        else:
                            top_pos = np.flatnonzero(finite_mask)

                        top_ids = active_item_ids[top_pos]
                        top_scores = scores[top_pos]
                        order = np.lexsort((top_ids, -top_scores))
                        results[uid] = [
                            (int(top_ids[pos]), float(top_scores[pos]))
                            for pos in order[:take]
                        ]

        # Handle users without trained latent factors or incomplete Top-K via fallback.
        if include_fallback and self.fallback_recommender is not None:
            for uid in ordered_users:
                if len(results[uid]) >= k:
                    continue
                if uid in fallback_users or len(results[uid]) < k:
                    needed = k - len(results[uid])
                    existing = {iid for iid, _ in results[uid]}
                    seen_or_selected = (
                        (seen_by_user[uid] | existing)
                        if exclude_seen
                        else existing
                    )
                    user_context = contexts.get(uid) if contexts is not None else None
                    fb_recs = self._call_fallback(
                        user_id=uid,
                        k=needed,
                        context=user_context,
                        seen_or_selected=seen_or_selected,
                        raw_history=raw_history_by_user[uid],
                    )
                    for iid in fb_recs:
                        nid = int(iid)
                        if allowed_items is not None and nid not in allowed_items:
                            continue
                        if nid not in seen_or_selected:
                            results[uid].append((nid, 0.0))
                            seen_or_selected.add(nid)
                            if len(results[uid]) == k:
                                break

        return results

    def save(self, output_dir: Path) -> None:
        """Persist latent factors, configuration, and interaction mappings."""
        data = self._require_fitted()
        output_dir.mkdir(parents=True, exist_ok=True)

        np.save(output_dir / self.USER_FACTORS_FILENAME, self.user_factors)
        np.save(output_dir / self.ITEM_FACTORS_FILENAME, self.item_factors)
        data.save(output_dir / self.INTERACTION_DIRNAME)

        config = {
            "factors": self.factors,
            "regularization": self.regularization,
            "alpha": self.alpha,
            "iterations": self.iterations,
            "random_state": self.random_state,
            "preference_threshold": self.preference_threshold,
            "confidence_scheme": self.confidence_scheme,
            "batch_size": self.batch_size,
            "init_std": self.init_std,
            "fit_duration_seconds": self.fit_duration_seconds,
            "iteration_durations": self.iteration_durations,
            "objective_history": self.objective_history,
            "n_users": data.n_users,
            "n_items": data.n_items,
            "n_active_users": self.n_active_users,
            "n_active_items": self.n_active_items,
        }
        (output_dir / self.CONFIG_FILENAME).write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        input_dir: Path,
        fallback_recommender: Any | None = None,
    ) -> ImplicitMFRecommender:
        """Load a saved ImplicitMFRecommender artifact."""
        config_path = input_dir / cls.CONFIG_FILENAME
        user_path = input_dir / cls.USER_FACTORS_FILENAME
        item_path = input_dir / cls.ITEM_FACTORS_FILENAME
        interaction_dir = input_dir / cls.INTERACTION_DIRNAME

        for path in (config_path, user_path, item_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing ImplicitMF artifact: {path}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        recommender = cls(
            factors=int(config["factors"]),
            regularization=float(config["regularization"]),
            alpha=float(config["alpha"]),
            iterations=int(config["iterations"]),
            random_state=int(config["random_state"]),
            preference_threshold=float(config["preference_threshold"]),
            confidence_scheme=config["confidence_scheme"],
            batch_size=int(config["batch_size"]),
            init_std=float(config.get("init_std", 0.01)),
            fallback_recommender=fallback_recommender,
        )

        data = InteractionMatrixData.load(interaction_dir)
        user_factors = np.load(user_path).astype(np.float32, copy=False)
        item_factors = np.load(item_path).astype(np.float32, copy=False)

        if user_factors.shape != (data.n_users, recommender.factors):
            raise ValueError(
                f"User factor shape mismatch: {user_factors.shape} vs "
                f"({data.n_users}, {recommender.factors})"
            )
        if item_factors.shape != (data.n_items, recommender.factors):
            raise ValueError(
                f"Item factor shape mismatch: {item_factors.shape} vs "
                f"({data.n_items}, {recommender.factors})"
            )

        recommender.interaction_data = data
        recommender.user_factors = user_factors
        recommender.item_factors = item_factors
        recommender._active_user_mask = np.diff(data.matrix.indptr) > 0
        recommender._active_item_mask = (
            np.bincount(data.matrix.indices, minlength=data.n_items) > 0
        )
        recommender.fit_duration_seconds = float(
            config.get("fit_duration_seconds", 0.0)
        )
        recommender.iteration_durations = [
            float(x) for x in config.get("iteration_durations", [])
        ]
        recommender.objective_history = [
            float(x) for x in config.get("objective_history", [])
        ]
        return recommender

    @staticmethod
    def _solve_als_half_step(
        interaction_csr: sp.csr_matrix,
        fixed_factors: np.ndarray,
        alpha: float,
        regularization: float,
        batched_max_degree: int = 8,
        chunk_size: int = 4096,
    ) -> np.ndarray:
        """
        Solve exact HKV normal equations for all rows of `interaction_csr`:
            (F^T F + F_u^T (C_u - I) F_u + lambda * I) x_u = F_u^T C_u p_u
        """
        n_entities = interaction_csr.shape[0]
        n_other, f = fixed_factors.shape
        out = np.zeros((n_entities, f), dtype=np.float32)

        if n_entities == 0 or n_other == 0:
            return out

        F = fixed_factors.astype(np.float64, copy=False)
        base_A = F.T @ F
        base_A[np.diag_indices(f)] += regularization

        degrees = np.diff(interaction_csr.indptr)

        # Degree 1: exact Sherman-Morrison closed form.
        deg1_rows = np.flatnonzero(degrees == 1)
        if deg1_rows.size > 0:
            Z = np.linalg.solve(base_A, F.T).T  # shape: (n_other, f)
            gamma = np.sum(F * Z, axis=1)  # y_i^T A^{-1} y_i

            ptrs_1 = interaction_csr.indptr[deg1_rows]
            cols_1 = interaction_csr.indices[ptrs_1]
            r_1 = interaction_csr.data[ptrs_1].astype(np.float64, copy=False)
            s_1 = alpha * r_1
            c_1 = 1.0 + s_1
            denom_1 = 1.0 + s_1 * gamma[cols_1]
            scale_1 = c_1 / denom_1
            out[deg1_rows] = (Z[cols_1] * scale_1[:, None]).astype(np.float32)

        # Degrees 2..batched_max_degree: exact batched linear solves grouped by degree.
        for deg in range(2, batched_max_degree + 1):
            deg_rows = np.flatnonzero(degrees == deg)
            if deg_rows.size == 0:
                continue

            offsets = np.arange(deg, dtype=np.int64)[None, :]
            for start in range(0, deg_rows.size, chunk_size):
                chunk_rows = deg_rows[start : start + chunk_size]
                ptrs = interaction_csr.indptr[chunk_rows][:, None] + offsets
                cols = interaction_csr.indices[ptrs]  # (B, deg)
                r_vals = interaction_csr.data[ptrs].astype(np.float64, copy=False)
                s_vals = alpha * r_vals
                c_vals = 1.0 + s_vals

                F_batch = F[cols]  # (B, deg, f)
                lhs = base_A[None, :, :] + np.einsum(
                    "bdf,bd,bdg->bfg",
                    F_batch,
                    s_vals,
                    F_batch,
                )
                rhs = np.einsum("bdf,bd->bf", F_batch, c_vals)
                sol = np.linalg.solve(lhs, rhs[..., None])[..., 0]
                out[chunk_rows] = sol.astype(np.float32)

        # Higher-degree entities (> batched_max_degree).
        high_rows = np.flatnonzero(degrees > batched_max_degree)
        for row in high_rows.tolist():
            start = int(interaction_csr.indptr[row])
            end = int(interaction_csr.indptr[row + 1])
            cols = interaction_csr.indices[start:end]
            r_vals = interaction_csr.data[start:end].astype(np.float64, copy=False)
            s_vals = alpha * r_vals
            c_vals = 1.0 + s_vals

            F_u = F[cols]
            lhs = base_A + (F_u.T * s_vals) @ F_u
            rhs = F_u.T @ c_vals
            out[row] = np.linalg.solve(lhs, rhs).astype(np.float32)

        return out

    @staticmethod
    def _compute_objective_from_factors(
        user_item_csr: sp.csr_matrix,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        alpha: float,
        regularization: float,
    ) -> float:
        """
        Compute the exact full-matrix HKV objective in O(nnz*f + (n_u + n_i)*f^2)
        without materializing any dense user-item matrix.
        """
        X = user_factors.astype(np.float64, copy=False)
        Y = item_factors.astype(np.float64, copy=False)

        XtX = X.T @ X
        YtY = Y.T @ Y
        unweighted_sq_sum = float(np.sum(XtX * YtY))

        coo = user_item_csr.tocoo()
        if coo.nnz > 0:
            preds = np.sum(X[coo.row] * Y[coo.col], axis=1)
            c_vals = 1.0 + alpha * coo.data.astype(np.float64, copy=False)
            observed_delta = float(
                np.sum(c_vals * np.square(1.0 - preds) - np.square(preds))
            )
        else:
            observed_delta = 0.0

        reg_term = regularization * (float(np.sum(X * X)) + float(np.sum(Y * Y)))
        return unweighted_sq_sum + observed_delta + reg_term

    def _call_fallback(
        self,
        user_id: int,
        k: int,
        context: Mapping[str, object] | None,
        seen_or_selected: set[int],
        raw_history: Sequence[object],
    ) -> list[int]:
        fb = self.fallback_recommender
        if fb is None or k <= 0:
            return []

        # HybridRecommender / ContentBasedRecommender / PopularityRecommender compatible call.
        if hasattr(fb, "recommend"):
            try:
                return list(
                    fb.recommend(
                        user_id=user_id,
                        k=k,
                        context=context,
                        history=list(seen_or_selected)
                        if not raw_history or not isinstance(raw_history[0], Mapping)
                        else list(raw_history),
                    )
                )
            except TypeError:
                return list(
                    fb.recommend(
                        user_id=user_id,
                        k=k,
                        history=list(seen_or_selected),
                    )
                )

        if hasattr(fb, "recommend_batch"):
            batch_out = fb.recommend_batch(
                user_histories={user_id: list(raw_history)},
                k=k,
            )
            return list(batch_out.get(user_id, []))

        return []

    @staticmethod
    def _extract_seen_items(history_rows: Sequence[object]) -> set[int]:
        seen: set[int] = set()
        for row in history_rows:
            if isinstance(row, Mapping):
                if row.get("item_id") is not None:
                    seen.add(int(row["item_id"]))
            else:
                seen.add(int(row))
        return seen

    def _require_fitted(self) -> InteractionMatrixData:
        if self.interaction_data is None:
            raise RuntimeError("ImplicitMFRecommender must be fitted before use.")
        return self.interaction_data
