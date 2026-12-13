from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING

from src.api.exceptions import (
    InvalidRequestError,
    ModelNotReadyError,
    ResourceNotFoundError,
)
from src.api.schemas.products import (
    ProductDetailResponse,
    SimilarProductItem,
    SimilarProductsResponse,
)
from src.api.schemas.recommendations import (
    BatchRecommendationItemResult,
    BatchRecommendationResponse,
    RecommendationResponse,
    RecommendedProduct,
)
from src.api.services.model_service import ModelService

if TYPE_CHECKING:
    from src.candidate_generation.config import CandidatePoolConfig
    from src.ranking.inference import RankedRecommendationResult

logger = logging.getLogger(__name__)


class RecommendationService:
    """Business service bridging FastAPI HTTP requests and Phase 5/6 inference."""

    def __init__(self, model_service: ModelService) -> None:
        self.models = model_service

    def _ensure_recommendation_ready(self) -> None:
        if not self.models.is_ready or self.models.engine is None:
            raise ModelNotReadyError(
                self.models.initialization_error
                or "Recommendation models are not ready yet."
            )

    def _build_pool_override(
        self,
        *,
        k: int,
        exclude_seen: bool,
        category: str | None,
    ) -> CandidatePoolConfig | None:
        engine = self.models.engine
        assert engine is not None
        base_cfg = engine.orchestrator.config

        allowed_items: set[int] | None = base_cfg.available_items
        if category is not None and self.models.catalog is not None:
            cat_items = self.models.catalog.category_items.get(category, set())
            allowed_items = (
                (allowed_items & cat_items) if allowed_items is not None else set(cat_items)
            )

        needed_pool = max(base_cfg.max_candidates, k)
        if (
            exclude_seen == base_cfg.exclude_seen
            and allowed_items is base_cfg.available_items
            and needed_pool == base_cfg.max_candidates
        ):
            return None

        updated_sources = {
            name: replace(src_cfg, top_n=max(src_cfg.top_n, k))
            for name, src_cfg in base_cfg.sources.items()
        }
        return replace(
            base_cfg,
            sources=updated_sources,
            max_candidates=needed_pool,
            exclude_seen=exclude_seen,
            available_items=allowed_items,
        )

    def _to_recommended_products(
        self,
        result: RankedRecommendationResult,
        *,
        include_scores: bool,
    ) -> list[RecommendedProduct]:
        catalog = self.models.catalog
        items: list[RecommendedProduct] = []
        for rec in result.recommendations:
            cat = rec.metadata.get("inferred_category")
            if cat is None and catalog is not None:
                cat = catalog.categories.get(rec.item_id)
            title = catalog.titles.get(rec.item_id) if catalog is not None else None
            items.append(
                RecommendedProduct(
                    product_id=rec.item_id,
                    rank=rec.rank,
                    score=round(float(rec.score), 6) if include_scores else None,
                    sources=list(rec.sources),
                    inferred_category=str(cat) if cat else None,
                    product_title=title or None,
                )
            )
        return items

    def recommend_for_user(
        self,
        *,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True,
        category: str | None = None,
        include_scores: bool = True,
    ) -> RecommendationResponse:
        """Generate ranked Top-K recommendations for a single user synchronously."""
        self._ensure_recommendation_ready()
        max_k = self.models.settings.max_k
        if k <= 0 or k > max_k:
            raise InvalidRequestError(f"k must be between 1 and {max_k}")

        assert self.models.engine is not None
        assert self.models.history_store is not None

        t0 = time.perf_counter()
        history = self.models.history_store.get_user_history(user_id)
        pool_override = self._build_pool_override(
            k=k,
            exclude_seen=exclude_seen,
            category=category,
        )
        context = {"category": category} if category is not None else None

        res = self.models.engine.recommend(
            user_id=user_id,
            k=k,
            history=history,
            context=context,
            pool_config_override=pool_override,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "recommend user_id=%s k=%d returned=%d cg_ms=%.2f feat_ms=%.2f rank_ms=%.2f total_ms=%.2f fallback=%s",
            user_id,
            k,
            len(res.recommendations),
            res.candidate_generation_ms,
            res.feature_extraction_ms,
            res.ranking_ms,
            elapsed_ms,
            res.fallback_reason,
        )
        products = self._to_recommended_products(res, include_scores=include_scores)
        return RecommendationResponse(
            user_id=user_id,
            recommendations=products,
            count=len(products),
            used_fallback=res.used_fallback,
            fallback_reason=res.fallback_reason,
            latency_ms=round(elapsed_ms, 3),
        )

    def recommend_batch(
        self,
        *,
        user_ids: list[int],
        k: int = 10,
        exclude_seen: bool = True,
        category: str | None = None,
        include_scores: bool = True,
    ) -> BatchRecommendationResponse:
        """Execute bounded batch inference preserving per-user order and partial errors."""
        self._ensure_recommendation_ready()
        max_k = self.models.settings.max_k
        max_batch = self.models.settings.max_batch_size
        if k <= 0 or k > max_k:
            raise InvalidRequestError(f"k must be between 1 and {max_k}")
        if not user_ids or len(user_ids) > max_batch:
            raise InvalidRequestError(
                f"Batch user_ids size must be between 1 and {max_batch}"
            )

        assert self.models.engine is not None
        assert self.models.history_store is not None

        t0 = time.perf_counter()
        unique_uids = list(dict.fromkeys(int(u) for u in user_ids))
        histories: dict[int, list[dict[str, object]]] = {}
        user_errors: dict[int, str] = {}

        for uid in unique_uids:
            try:
                histories[uid] = self.models.history_store.get_user_history(uid)
            except (TypeError, ValueError, RuntimeError) as exc:
                user_errors[uid] = f"{type(exc).__name__}: {exc}"

        pool_override = self._build_pool_override(
            k=k,
            exclude_seen=exclude_seen,
            category=category,
        )
        contexts = (
            {uid: {"category": category} for uid in histories}
            if category is not None
            else None
        )

        batch_results: dict[int, RankedRecommendationResult] = {}
        if histories:
            try:
                batch_results = self.models.engine.recommend_batch(
                    histories,
                    k=k,
                    contexts=contexts,
                    pool_config_override=pool_override,
                )
            except (RuntimeError, ValueError, TypeError, FloatingPointError):
                # Fall back to isolated per-user evaluation so partial batch errors are reported.
                for uid, hist in histories.items():
                    try:
                        batch_results[uid] = self.models.engine.recommend(
                            user_id=uid,
                            k=k,
                            history=hist,
                            context=contexts.get(uid) if contexts else None,
                            pool_config_override=pool_override,
                        )
                    except (RuntimeError, ValueError, TypeError, FloatingPointError) as u_exc:
                        user_errors[uid] = f"{type(u_exc).__name__}: {u_exc}"

        response_items: list[BatchRecommendationItemResult] = []
        succeeded = 0
        failed = 0
        for raw_uid in user_ids:
            uid = int(raw_uid)
            if uid in user_errors:
                failed += 1
                response_items.append(
                    BatchRecommendationItemResult(
                        user_id=uid,
                        status="error",
                        error=user_errors[uid],
                    )
                )
            elif uid in batch_results:
                succeeded += 1
                res = batch_results[uid]
                products = self._to_recommended_products(res, include_scores=include_scores)
                response_items.append(
                    BatchRecommendationItemResult(
                        user_id=uid,
                        status="ok",
                        recommendations=products,
                        count=len(products),
                        used_fallback=res.used_fallback,
                        fallback_reason=res.fallback_reason,
                    )
                )
            else:
                failed += 1
                response_items.append(
                    BatchRecommendationItemResult(
                        user_id=uid,
                        status="error",
                        error="User processing returned no result",
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "recommend_batch users=%d succeeded=%d failed=%d k=%d total_ms=%.2f",
            len(user_ids),
            succeeded,
            failed,
            k,
            elapsed_ms,
        )
        return BatchRecommendationResponse(
            results=response_items,
            total_users=len(user_ids),
            succeeded_users=succeeded,
            failed_users=failed,
            total_latency_ms=round(elapsed_ms, 3),
        )

    def get_product_details(self, product_id: int) -> ProductDetailResponse:
        """Retrieve product metadata strictly from the loaded catalog."""
        if not self.models.product_catalog_ready or self.models.catalog is None:
            raise ModelNotReadyError("Product catalog is unavailable.")
        row = self.models.catalog.get(int(product_id))
        if row is None:
            raise ResourceNotFoundError(f"Product {product_id} was not found.")
        return ProductDetailResponse(**row)

    def get_similar_products(
        self,
        *,
        product_id: int,
        k: int = 10,
        method: str = "auto",
    ) -> SimilarProductsResponse:
        """Retrieve top-K similar products using CF or Content similarity."""
        max_k = self.models.settings.max_k
        if k <= 0 or k > max_k:
            raise InvalidRequestError(f"k must be between 1 and {max_k}")

        method_used, neighbors = self.models.get_similar_products(
            product_id=product_id,
            k=k,
            method=method,
        )
        catalog = self.models.catalog
        items = [
            SimilarProductItem(
                product_id=iid,
                rank=idx,
                score=round(float(score), 6),
                source="item_item_cf" if method_used == "item_item_cf" else "content_based",
                inferred_category=catalog.categories.get(iid) if catalog else None,
                product_title=(catalog.titles.get(iid) or None) if catalog else None,
            )
            for idx, (iid, score) in enumerate(neighbors, start=1)
        ]
        return SimilarProductsResponse(
            product_id=int(product_id),
            method_used=method_used,
            similar_products=items,
            count=len(items),
        )
