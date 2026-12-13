from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from src.candidate_generation.base import (
    CandidateGenerator,
    extract_seen_items,
    filter_and_rank_scored_items,
    validate_k,
    validate_user_id,
)
from src.candidate_generation.schemas import SourceCandidate
from src.recommenders.popularity import PopularityRecommender


class PopularityCandidateGenerator(CandidateGenerator):
    """Candidate generator backed by Phase 2 PopularityRecommender."""

    def __init__(
        self,
        recommender: PopularityRecommender,
        *,
        name: str = "popularity",
        item_categories: Mapping[int, str] | None = None,
        infer_category_from_history: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.recommender = recommender
        self.item_categories: dict[int, str] = (
            {
                int(iid): str(cat).strip()
                for iid, cat in item_categories.items()
                if str(cat).strip()
            }
            if item_categories is not None
            else {}
        )
        self.infer_category_from_history = infer_category_from_history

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
        uid = validate_user_id(user_id)
        limit = validate_k(k)

        seen_items = extract_seen_items(history)
        resolved_context = self._resolve_context(context, seen_items)

        scored = self.recommender.recommend_with_scores(
            user_id=uid,
            k=limit,
            context=resolved_context,
            history=seen_items if exclude_seen else None,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
        )
        return filter_and_rank_scored_items(
            scored_items=scored,
            source=self.name,
            k=limit,
            seen_items=seen_items,
            exclude_seen=exclude_seen,
            allowed_items=allowed_items,
            preserve_order=True,
        )

    def _resolve_context(
        self,
        context: Mapping[str, Any] | None,
        seen_items: set[int],
    ) -> Mapping[str, Any] | None:
        if context is not None and context.get("category") is not None:
            return context
        if not self.infer_category_from_history or not self.item_categories:
            return context

        categories = [
            self.item_categories[iid]
            for iid in seen_items
            if iid in self.item_categories and self.item_categories[iid] != "Other"
        ]
        if not categories:
            return context
        top_category = Counter(categories).most_common(1)[0][0]
        return {"category": top_category}
