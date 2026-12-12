from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.popularity import PopularityRecommender


class HybridRecommender:
    """Hybrid recommender combining content and category-aware popularity."""

    def __init__(
        self,
        content_recommender: ContentBasedRecommender,
        popularity_recommender: PopularityRecommender,
        batch_size: int = 64,
        item_categories: Mapping[int, str] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self.content_recommender = content_recommender
        self.popularity_recommender = popularity_recommender
        self.batch_size = batch_size
        self.item_categories: dict[int, str] = (
            {
                int(item_id): str(category).strip()
                for item_id, category in item_categories.items()
                if str(category).strip()
            }
            if item_categories is not None
            else {}
        )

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

        normalized_user_id = int(user_id)
        normalized_history = self._normalize_history(history)
        contexts = (
            {normalized_user_id: context}
            if context is not None
            else None
        )

        results = self.recommend_batch(
            user_histories={normalized_user_id: normalized_history},
            k=k,
            contexts=contexts,
        )
        return results.get(normalized_user_id, [])

    def recommend_batch(
        self,
        user_histories: Mapping[
            int,
            Sequence[object],
        ],
        k: int = 10,
        contexts: Mapping[int, Mapping[str, object]] | None = None,
    ) -> dict[int, list[int]]:
        """Generate hybrid Top-K recommendations for multiple users."""

        if k <= 0:
            raise ValueError("k must be greater than 0")

        normalized_histories: dict[int, list[Mapping[str, object]]] = {
            int(user_id): self._normalize_history(history_rows)
            for user_id, history_rows in user_histories.items()
        }

        # Generate personalized content recommendations.
        content_results = self.content_recommender.recommend_batch(
            user_histories=normalized_histories,
            k=k,
            batch_size=self.batch_size,
        )

        hybrid_results: dict[int, list[int]] = {}

        for normalized_user_id, history_rows in normalized_histories.items():
            seen_items = {
                int(row["item_id"])
                for row in history_rows
            }

            content_recommendations = list(
                content_results.get(normalized_user_id, [])
            )

            recommendations: list[int] = []
            recommended_items: set[int] = set()

            for item_id in content_recommendations:
                normalized_item_id = int(item_id)

                if (
                    normalized_item_id not in seen_items
                    and normalized_item_id not in recommended_items
                ):
                    recommendations.append(normalized_item_id)
                    recommended_items.add(normalized_item_id)
                    if len(recommendations) == k:
                        break

            # Fill missing recommendation slots using category-aware popularity.
            if len(recommendations) < k:
                user_context = (
                    contexts.get(normalized_user_id)
                    if contexts is not None
                    else None
                )
                fallback_context = self._resolve_fallback_context(
                    history_rows=history_rows,
                    context=user_context,
                )

                fallback_recommendations = (
                    self.popularity_recommender.recommend(
                        user_id=normalized_user_id,
                        k=k - len(recommendations),
                        context=fallback_context,
                        history=seen_items | recommended_items,
                    )
                )

                for item_id in fallback_recommendations:
                    normalized_item_id = int(item_id)

                    if (
                        normalized_item_id not in seen_items
                        and normalized_item_id not in recommended_items
                    ):
                        recommendations.append(normalized_item_id)
                        recommended_items.add(normalized_item_id)

                    if len(recommendations) == k:
                        break

            hybrid_results[normalized_user_id] = recommendations[:k]

        return hybrid_results

    def _resolve_fallback_context(
        self,
        history_rows: list[Mapping[str, object]],
        context: Mapping[str, object] | None,
    ) -> Mapping[str, object] | None:
        """Use explicit category context or infer a preferred category from history."""
        if context is not None and context.get("category") is not None:
            explicit_category = str(context["category"]).strip()
            if explicit_category and explicit_category != "Other":
                return {"category": explicit_category}
            return None

        inferred_category = self._infer_preferred_category(history_rows)
        if inferred_category is not None:
            return {"category": inferred_category}

        return context

    def _infer_preferred_category(
        self,
        history_rows: list[Mapping[str, object]],
    ) -> str | None:
        """Infer the user's top non-'Other' category from positive or neutral history."""
        if not self.item_categories or not history_rows:
            return None

        category_weights: dict[str, float] = {}

        for row in history_rows:
            item_id = int(row["item_id"])
            category = self.item_categories.get(item_id)
            if not category or category == "Other":
                continue

            raw_rating = row.get("rating")
            if raw_rating is not None:
                rating = float(raw_rating)
                if rating < 3.0:
                    continue
                weight = 2.0 if rating >= 4.0 else 0.5
            else:
                weight = 1.0

            category_weights[category] = (
                category_weights.get(category, 0.0) + weight
            )

        if not category_weights:
            return None

        return max(
            category_weights.items(),
            key=lambda pair: (pair[1], pair[0]),
        )[0]

    @staticmethod
    def _normalize_history(
        history: Iterable[object] | None,
    ) -> list[Mapping[str, object]]:
        if history is None:
            return []

        normalized: list[Mapping[str, object]] = []
        for row in history:
            if isinstance(row, Mapping):
                normalized.append(row)
            else:
                normalized.append({"item_id": int(row)})
        return normalized
