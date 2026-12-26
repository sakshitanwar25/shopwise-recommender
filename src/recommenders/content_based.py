from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from src.retrieval.base_index import BaseVectorIndex

DEFAULT_EMBEDDINGS_PATH = Path(
    "data/processed/item_embeddings_v2.parquet"
)

DEFAULT_BATCH_SIZE = 64


class ContentBasedRecommender:
    """Content-based recommender using item embeddings."""

    def __init__(
        self,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        decay_rate: float = 0.001,
        vector_index: BaseVectorIndex | None = None,
    ) -> None:
        if decay_rate < 0:
            raise ValueError(
                "decay_rate must be non-negative"
            )

        self.embeddings_path = embeddings_path
        self.decay_rate = decay_rate
        self.vector_index: BaseVectorIndex | None = vector_index

        if vector_index is not None:
            self.item_ids = vector_index.store.item_ids
            self.embeddings = vector_index.store.embeddings
            self._item_index = vector_index.store._item_to_row
        else:
            self.item_ids: np.ndarray = np.array(
                [],
                dtype=np.int64,
            )

            self.embeddings: np.ndarray = np.empty(
                (0, 0),
                dtype=np.float32,
            )

            self._item_index: dict[int, int] = {}

    @classmethod
    def from_vector_index(
        cls,
        vector_index: BaseVectorIndex,
        *,
        decay_rate: float = 0.001,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    ) -> ContentBasedRecommender:
        """Create a ContentBasedRecommender backed directly by an ANN or exact BaseVectorIndex."""
        return cls(
            embeddings_path=embeddings_path,
            decay_rate=decay_rate,
            vector_index=vector_index,
        )

    def fit(self) -> ContentBasedRecommender:
        """Load precomputed item embeddings."""

        df = pl.read_parquet(
            self.embeddings_path
        )

        embedding_columns = [
            column
            for column in df.columns
            if column.startswith("embedding_")
        ]

        if not embedding_columns:
            raise ValueError(
                "No embedding columns found"
            )

        self.item_ids = df["item_id"].to_numpy()

        self.embeddings = np.ascontiguousarray(
            df.select(embedding_columns)
            .to_numpy()
            .astype(
                np.float32,
                copy=False,
            ),
            dtype=np.float32,
        )

        if self.embeddings.shape[0] != len(
            self.item_ids
        ):
            raise ValueError(
                "Item IDs and embeddings have "
                "different sizes"
            )

        self._item_index = {
            int(item_id): index
            for index, item_id in enumerate(
                self.item_ids
            )
        }

        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, object] | None = None,
        history: Iterable[object] | None = None,
    ) -> list[int]:
        """Recommend items using a user's history."""

        del user_id
        del context

        if k <= 0:
            raise ValueError(
                "k must be greater than 0"
            )

        history_rows = list(
            history or []
        )

        if not history_rows:
            return (
                self.item_ids[:k]
                .astype(int)
                .tolist()
            )

        profile = self._build_user_profile(
            history_rows
        )

        if profile is None:
            return (
                self.item_ids[:k]
                .astype(int)
                .tolist()
            )

        similarities = self.embeddings @ profile

        seen_items = {
            self._extract_item_id(row)
            for row in history_rows
        }

        candidate_mask = np.ones(
            len(self.item_ids),
            dtype=bool,
        )

        if seen_items:
            seen_indices = [
                self._item_index[item_id]
                for item_id in seen_items
                if item_id in self._item_index
            ]

            candidate_mask[
                seen_indices
            ] = False

        candidate_indices = np.flatnonzero(
            candidate_mask
        )

        if len(candidate_indices) == 0:
            return []

        candidate_count = min(
            k,
            len(candidate_indices),
        )

        candidate_scores = similarities[
            candidate_indices
        ]

        if candidate_count < len(
            candidate_indices
        ):
            top_positions = np.argpartition(
                -candidate_scores,
                candidate_count - 1,
            )[:candidate_count]
        else:
            top_positions = np.arange(
                candidate_count
            )

        top_positions = top_positions[
            np.argsort(
                -candidate_scores[
                    top_positions
                ]
            )
        ]

        top_indices = candidate_indices[
            top_positions
        ]

        return [
            int(self.item_ids[index])
            for index in top_indices
        ]

    def recommend_batch(
        self,
        user_histories: Mapping[
            int,
            list[Mapping[str, object]],
        ],
        k: int = 10,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[int, list[int]]:
        """Generate Top-K recommendations for multiple users."""
        scored = self.recommend_batch_with_scores(
            user_histories=user_histories,
            k=k,
            batch_size=batch_size,
            exclude_seen=True,
            allowed_items=None,
        )
        return {
            user_id: [item_id for item_id, _ in items]
            for user_id, items in scored.items()
        }

    def recommend_batch_with_scores(
        self,
        user_histories: Mapping[
            int,
            list[Mapping[str, object]],
        ],
        k: int = 10,
        batch_size: int = DEFAULT_BATCH_SIZE,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> dict[int, list[tuple[int, float]]]:
        """Generate Top-K recommendations with cosine similarity scores."""

        if k <= 0:
            raise ValueError(
                "k must be greater than 0"
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than 0"
            )

        if len(self.item_ids) == 0:
            return {}

        allowed_mask: np.ndarray | None = None
        if allowed_items is not None:
            allowed_mask = np.fromiter(
                (int(iid) in allowed_items for iid in self.item_ids),
                dtype=bool,
                count=len(self.item_ids),
            )

        user_ids: list[int] = []
        profiles: list[np.ndarray] = []

        seen_items_by_user: dict[
            int,
            set[int],
        ] = {}

        for user_id, user_history in (
            user_histories.items()
        ):
            history_rows = list(
                user_history
            )

            profile = self._build_user_profile(
                history_rows
            )

            if profile is None:
                continue

            normalized_user_id = int(
                user_id
            )

            user_ids.append(
                normalized_user_id
            )

            profiles.append(profile)

            seen_items_by_user[
                normalized_user_id
            ] = {
                self._extract_item_id(row)
                for row in history_rows
            }

        if not profiles:
            return {}

        if self.vector_index is not None:
            results: dict[int, list[tuple[int, float]]] = {}
            for start in range(0, len(user_ids), batch_size):
                end = start + batch_size
                batch_user_ids = user_ids[start:end]
                batch_profiles = np.vstack(profiles[start:end]).astype(
                    np.float32,
                    copy=False,
                )
                excl_list = (
                    [seen_items_by_user[uid] for uid in batch_user_ids]
                    if exclude_seen
                    else None
                )
                hits_batch = self.vector_index.search_batch(
                    batch_profiles,
                    k=k,
                    exclude_items_per_query=excl_list,
                    allowed_items=allowed_items,
                )
                for uid, hits in zip(batch_user_ids, hits_batch, strict=True):
                    results[uid] = hits
            return results

        results = {}

        # Process users in chunks so that we do
        # not create one huge user × item matrix.
        for start in range(
            0,
            len(user_ids),
            batch_size,
        ):
            end = start + batch_size

            batch_user_ids = user_ids[
                start:end
            ]

            batch_profiles = profiles[
                start:end
            ]

            profile_matrix = np.vstack(
                batch_profiles
            )

            similarities = (
                profile_matrix
                @ self.embeddings.T
            )

            for row_index, user_id in enumerate(
                batch_user_ids
            ):
                scores = similarities[
                    row_index
                ]

                seen_items = (
                    seen_items_by_user[
                        user_id
                    ]
                )

                needs_copy = (
                    (exclude_seen and bool(seen_items))
                    or allowed_mask is not None
                )
                if needs_copy:
                    scores = scores.copy()

                if allowed_mask is not None:
                    scores[~allowed_mask] = -np.inf

                if exclude_seen and seen_items:
                    seen_indices = [
                        self._item_index[item_id]
                        for item_id in seen_items
                        if item_id in self._item_index
                    ]
                    if seen_indices:
                        scores[
                            seen_indices
                        ] = -np.inf

                finite_mask = np.isfinite(scores)
                n_available = int(np.count_nonzero(finite_mask))
                if n_available == 0:
                    results[user_id] = []
                    continue

                candidate_count = min(
                    k,
                    n_available,
                )

                if candidate_count < len(scores):
                    top_indices = np.argpartition(
                        -scores,
                        candidate_count - 1,
                    )[:candidate_count]
                else:
                    top_indices = np.flatnonzero(finite_mask)

                top_ids = self.item_ids[top_indices]
                top_scores = scores[top_indices]
                order = np.lexsort((top_ids, -top_scores))

                results[user_id] = [
                    (
                        int(top_ids[pos]),
                        float(top_scores[pos]),
                    )
                    for pos in order[:k]
                    if np.isfinite(top_scores[pos])
                ]

        return results

    def _build_user_profile(
        self,
        history: list[object],
    ) -> np.ndarray | None:
        """Build a recency- and rating-weighted user profile."""

        usable_rows: list[
            tuple[int, float, datetime]
        ] = []

        for row in history:
            item_id = self._extract_item_id(
                row
            )

            index = self._item_index.get(
                item_id
            )

            if index is None:
                continue

            event_ts = self._extract_timestamp(
                row
            )

            rating = self._extract_rating(
                row
            )

            if event_ts is None:
                continue

            rating_weight = (
                self._rating_weight(
                    rating
                )
            )

            if rating_weight <= 0:
                continue

            usable_rows.append(
                (
                    index,
                    rating_weight,
                    event_ts,
                )
            )

        if not usable_rows:
            return None

        reference_time = max(
            event_ts
            for _, _, event_ts
            in usable_rows
        )

        weighted_embeddings = []
        weights = []

        for (
            index,
            rating_weight,
            event_ts,
        ) in usable_rows:
            age_days = (
                reference_time - event_ts
            ).total_seconds() / 86_400

            recency_weight = np.exp(
                -self.decay_rate
                * age_days
            )

            weight = (
                rating_weight
                * recency_weight
            )

            weighted_embeddings.append(
                self.embeddings[index]
                * weight
            )

            weights.append(weight)

        total_weight = sum(weights)

        if total_weight <= 0:
            return None

        profile = (
            np.sum(
                weighted_embeddings,
                axis=0,
            )
            / total_weight
        )

        norm = np.linalg.norm(
            profile
        )

        if norm == 0:
            return None

        return profile / norm

    @staticmethod
    def _extract_item_id(
        row: object,
    ) -> int:
        if isinstance(row, Mapping):
            return int(
                row["item_id"]
            )

        return int(row)

    @staticmethod
    def _extract_timestamp(
        row: object,
    ) -> datetime | None:
        if not isinstance(
            row,
            Mapping,
        ):
            return None

        value = row.get(
            "event_ts"
        )

        if isinstance(
            value,
            datetime,
        ):
            return value

        return None

    @staticmethod
    def _extract_rating(
        row: object,
    ) -> float | None:
        if not isinstance(
            row,
            Mapping,
        ):
            return None

        value = row.get(
            "rating"
        )

        if value is None:
            return None

        return float(value)

    @staticmethod
    def _rating_weight(
        rating: float | None,
    ) -> float:
        if rating is None:
            return 1.0

        if rating >= 4:
            return 2.0

        if rating >= 3:
            return 0.5

        return 0.0