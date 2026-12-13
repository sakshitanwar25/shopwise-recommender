from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.candidate_generation.base import (
    CandidateGenerator,
    extract_item_id,
    extract_seen_items,
    filter_and_rank_scored_items,
    validate_k,
    validate_user_id,
)
from src.candidate_generation.schemas import SourceCandidate
from src.recommenders.item_item_cf import ItemItemCFRecommender


class ItemItemCFCandidateGenerator(CandidateGenerator):
    """Candidate generator backed by Phase 4 ItemItemCFRecommender."""

    def __init__(
        self,
        recommender: ItemItemCFRecommender,
        *,
        name: str = "item_item_cf",
        use_training_history_when_empty: bool = True,
    ) -> None:
        super().__init__(name=name)
        self.recommender = recommender
        self.use_training_history_when_empty = use_training_history_when_empty

    @classmethod
    def from_artifact(
        cls,
        model_dir: Path,
        *,
        name: str = "item_item_cf",
        use_training_history_when_empty: bool = True,
    ) -> ItemItemCFCandidateGenerator:
        """Load a persisted ItemItemCF artifact once for reuse across requests."""
        recommender = ItemItemCFRecommender.load(model_dir)
        return cls(
            recommender=recommender,
            name=name,
            use_training_history_when_empty=use_training_history_when_empty,
        )

    def _resolve_history_rows(
        self,
        uid: int,
        history: Sequence[object] | None,
    ) -> list[object]:
        if history is not None:
            sanitized = [row for row in history if extract_item_id(row) is not None]
            if sanitized or not self.use_training_history_when_empty:
                return sanitized

        if not self.use_training_history_when_empty:
            return []

        data = self.recommender.interaction_data
        if data is None:
            return []
        row_idx = data.user_index(uid)
        if row_idx is None:
            return []
        start = int(data.matrix.indptr[row_idx])
        end = int(data.matrix.indptr[row_idx + 1])
        if start == end:
            return []
        cols = data.matrix.indices[start:end]
        vals = data.matrix.data[start:end]
        return [
            {
                "item_id": int(data.item_ids[col]),
                "__preweighted__": float(val),
            }
            for col, val in zip(cols, vals, strict=True)
        ]

    def generate(
        self,
        user_id: int,
        k: int = 100,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> list[SourceCandidate]:
        del context
        uid = validate_user_id(user_id)
        limit = validate_k(k)

        resolved_history = self._resolve_history_rows(uid, history)
        if not resolved_history:
            return []

        scored = self.recommender.recommend_with_scores(
            user_id=uid,
            k=limit,
            history=resolved_history,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )
        seen_items = extract_seen_items(resolved_history)
        return filter_and_rank_scored_items(
            scored_items=scored,
            source=self.name,
            k=limit,
            seen_items=seen_items,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )

    def generate_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 100,
        *,
        contexts: Mapping[int, Mapping[str, Any]] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> dict[int, list[SourceCandidate]]:
        del contexts
        limit = validate_k(k)

        resolved_histories: dict[int, list[object]] = {}
        seen_by_user: dict[int, set[int]] = {}
        ordered_users: list[int] = []

        for raw_uid, history in user_histories.items():
            uid = validate_user_id(raw_uid)
            ordered_users.append(uid)
            resolved = self._resolve_history_rows(uid, history)
            resolved_histories[uid] = resolved
            seen_by_user[uid] = extract_seen_items(resolved)

        scored = self.recommender.recommend_batch_with_scores(
            user_histories=resolved_histories,
            k=limit,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )

        return {
            uid: filter_and_rank_scored_items(
                scored_items=scored.get(uid, []),
                source=self.name,
                k=limit,
                seen_items=seen_by_user[uid],
                exclude_seen=exclude_seen,
                allowed_items=allowed_items,
            )
            for uid in ordered_users
        }
