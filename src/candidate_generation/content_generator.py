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
from src.recommenders.content_based import DEFAULT_BATCH_SIZE, ContentBasedRecommender


class ContentBasedCandidateGenerator(CandidateGenerator):
    """Candidate generator backed by Phase 3 ContentBasedRecommender."""

    def __init__(
        self,
        recommender: ContentBasedRecommender,
        *,
        name: str = "content_based",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        super().__init__(name=name)
        self.recommender = recommender
        self.batch_size = batch_size

    @classmethod
    def from_embeddings(
        cls,
        embeddings_path: Path,
        *,
        decay_rate: float = 0.001,
        batch_size: int = DEFAULT_BATCH_SIZE,
        name: str = "content_based",
    ) -> ContentBasedCandidateGenerator:
        """Load precomputed item embeddings once and construct generator."""
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Content embeddings file not found: {embeddings_path}"
            )
        recommender = ContentBasedRecommender(
            embeddings_path=embeddings_path,
            decay_rate=decay_rate,
        ).fit()
        return cls(recommender=recommender, name=name, batch_size=batch_size)

    def _ensure_ready(self) -> None:
        if self.recommender.embeddings.shape[0] == 0 or len(self.recommender.item_ids) == 0:
            raise RuntimeError(
                "ContentBasedRecommender must be fitted before generating candidates"
            )

    @staticmethod
    def _sanitize_history(history: Sequence[object] | None) -> list[object]:
        if not history:
            return []
        sanitized: list[object] = []
        for row in history:
            item_id = extract_item_id(row)
            if item_id is not None:
                sanitized.append(row)
        return sanitized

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
        self._ensure_ready()

        sanitized = self._sanitize_history(history)
        if not sanitized:
            return []

        scored = self.recommender.recommend_batch_with_scores(
            user_histories={uid: sanitized},
            k=limit,
            batch_size=self.batch_size,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )
        seen_items = extract_seen_items(sanitized)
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
        self._ensure_ready()

        sanitized_histories: dict[int, list[object]] = {}
        seen_by_user: dict[int, set[int]] = {}
        ordered_users: list[int] = []

        for raw_uid, history in user_histories.items():
            uid = validate_user_id(raw_uid)
            ordered_users.append(uid)
            sanitized = self._sanitize_history(history)
            sanitized_histories[uid] = sanitized
            seen_by_user[uid] = extract_seen_items(sanitized)

        scored = self.recommender.recommend_batch_with_scores(
            user_histories=sanitized_histories,
            k=limit,
            batch_size=self.batch_size,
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
