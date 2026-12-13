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
from src.recommenders.implicit_mf import ImplicitMFRecommender


class ImplicitALSCandidateGenerator(CandidateGenerator):
    """Pure Implicit ALS candidate generator using learned HKV latent factors."""

    def __init__(
        self,
        recommender: ImplicitMFRecommender,
        *,
        name: str = "implicit_als",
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
        name: str = "implicit_als",
        use_training_history_when_empty: bool = True,
    ) -> ImplicitALSCandidateGenerator:
        """Load a persisted ImplicitMF artifact without silent fallback injection."""
        recommender = ImplicitMFRecommender.load(model_dir, fallback_recommender=None)
        return cls(
            recommender=recommender,
            name=name,
            use_training_history_when_empty=use_training_history_when_empty,
        )

    @staticmethod
    def _sanitize_history(history: Sequence[object] | None) -> list[object]:
        if history is None:
            return []
        return [row for row in history if extract_item_id(row) is not None]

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

        sanitized = self._sanitize_history(history)
        use_train_seen = (
            self.use_training_history_when_empty and len(sanitized) == 0
        )

        scored = self.recommender.recommend_batch_with_scores(
            user_histories={uid: sanitized},
            k=limit,
            use_training_history_when_empty=use_train_seen,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
            include_fallback=False,
        )

        seen_items = extract_seen_items(sanitized)
        if use_train_seen and self.recommender.interaction_data is not None:
            seen_items |= self.recommender.interaction_data.user_seen_items(uid)

        return filter_and_rank_scored_items(
            scored_items=scored.get(uid, []),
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

        sanitized_histories: dict[int, list[object]] = {}
        seen_by_user: dict[int, set[int]] = {}
        ordered_users: list[int] = []

        data = self.recommender.interaction_data
        for raw_uid, history in user_histories.items():
            uid = validate_user_id(raw_uid)
            ordered_users.append(uid)
            sanitized = self._sanitize_history(history)
            sanitized_histories[uid] = sanitized
            seen = extract_seen_items(sanitized)
            if self.use_training_history_when_empty and len(sanitized) == 0 and data is not None:
                seen |= data.user_seen_items(uid)
            seen_by_user[uid] = seen

        scored = self.recommender.recommend_batch_with_scores(
            user_histories=sanitized_histories,
            k=limit,
            use_training_history_when_empty=self.use_training_history_when_empty,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
            include_fallback=False,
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
