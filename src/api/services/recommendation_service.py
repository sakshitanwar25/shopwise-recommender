from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.api.exceptions import (
    InvalidRequestError,
    ModelNotReadyError,
    ResourceNotFoundError,
)
from src.api.schemas.products import (
    CatalogProductItem,
    CategoriesResponse,
    CategorySummaryItem,
    ProductDetailResponse,
    ProductListResponse,
    SimilarProductItem,
    SimilarProductsResponse,
    TrendingProductItem,
    TrendingProductsResponse,
)
from src.api.schemas.recommendations import (
    BatchRecommendationItemResult,
    BatchRecommendationResponse,
    RecommendationResponse,
    RecommendedProduct,
    SampleUserItem,
    SampleUsersResponse,
    UserHistoryItem,
    UserHistoryResponse,
)
from src.api.services.model_service import ModelService

if TYPE_CHECKING:
    from src.candidate_generation.config import CandidatePoolConfig
    from src.observability.metrics import ShopWiseMetrics
    from src.observability.tracing import TracingManager
    from src.ranking.inference import RankedRecommendationResult

logger = logging.getLogger(__name__)


class _BoundedTTLCache:
    """Thread-safe bounded LRU + TTL cache keyed safely with model generation."""

    def __init__(self, *, max_entries: int, ttl_seconds: float) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, val = item
            if self.ttl_seconds > 0.0 and now >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return val

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds > 0.0 else float("inf")
        with self._lock:
            self._entries[key] = (expires_at, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class RecommendationService:
    """Business service bridging FastAPI HTTP requests and Phase 5/6 inference."""

    def __init__(
        self,
        model_service: ModelService,
        *,
        metrics: ShopWiseMetrics | None = None,
        tracing: TracingManager | None = None,
    ) -> None:
        self.models = model_service
        self.metrics = metrics
        self.tracing = tracing
        cfg = model_service.settings
        self._cache: _BoundedTTLCache | None = (
            _BoundedTTLCache(
                max_entries=cfg.cache_max_entries,
                ttl_seconds=cfg.cache_ttl_seconds,
            )
            if cfg.cache_enabled
            else None
        )

    def invalidate_cache(self) -> None:
        if self._cache is not None:
            self._cache.clear()

    def _model_gen(self) -> int:
        return int(getattr(self.models, "model_generation", 0))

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
            row = catalog.get(rec.item_id) if catalog is not None else None
            title = (catalog.titles.get(rec.item_id) if catalog is not None else None) or (
                row.get("product_title") if row else None
            )
            items.append(
                RecommendedProduct(
                    product_id=rec.item_id,
                    rank=rec.rank,
                    score=round(float(rec.score), 6) if include_scores else None,
                    sources=list(rec.sources),
                    inferred_category=str(cat) if cat else None,
                    product_title=title or None,
                    price=row.get("price") if row else None,
                    average_rating=row.get("average_rating") if row else None,
                    rating_number=row.get("rating_number") if row else None,
                    image_url=row.get("image_url") if row else None,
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

        cache_key = (
            self._model_gen(),
            "rec",
            int(user_id),
            int(k),
            bool(exclude_seen),
            category,
            bool(include_scores),
        )
        if self._cache is not None and self.models.settings.cache_enabled:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        t0 = time.perf_counter()
        if self.tracing is not None:
            span_ctx = self.tracing.start_span(
                "recommendation.recommend_for_user",
                attributes={"shopwise.k": k, "shopwise.has_category_filter": category is not None},
            )
        else:
            from contextlib import nullcontext

            span_ctx = nullcontext()

        with span_ctx:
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
        if self.metrics is not None:
            self.metrics.recommendation_requests_total.labels(
                endpoint="single",
                cold_start="true" if res.used_fallback else "false",
            ).inc()
            self.metrics.stage_duration_seconds.labels(stage="candidate_generation").observe(
                max(0.0, res.candidate_generation_ms / 1000.0)
            )
            self.metrics.stage_duration_seconds.labels(stage="feature_extraction").observe(
                max(0.0, res.feature_extraction_ms / 1000.0)
            )
            self.metrics.stage_duration_seconds.labels(stage="ranking").observe(
                max(0.0, res.ranking_ms / 1000.0)
            )
            self.metrics.stage_duration_seconds.labels(stage="total").observe(
                max(0.0, elapsed_ms / 1000.0)
            )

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
        response = RecommendationResponse(
            user_id=user_id,
            recommendations=products,
            count=len(products),
            used_fallback=res.used_fallback,
            fallback_reason=res.fallback_reason,
            latency_ms=round(elapsed_ms, 3),
        )
        if self._cache is not None and self.models.settings.cache_enabled:
            self._cache.set(cache_key, response)
        return response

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
            if self.tracing is not None and self.tracing.enabled:
                batch_span_ctx = self.tracing.start_span(
                    "recommendation.recommend_batch",
                    attributes={"shopwise.batch_size": len(histories), "shopwise.k": k},
                )
            else:
                from contextlib import nullcontext

                batch_span_ctx = nullcontext()

            with batch_span_ctx:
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
        if self.metrics is not None:
            self.metrics.recommendation_requests_total.labels(
                endpoint="batch",
                cold_start="mixed",
            ).inc()
            self.metrics.stage_duration_seconds.labels(stage="batch").observe(
                max(0.0, elapsed_ms / 1000.0)
            )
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
        cache_key = (self._model_gen(), "detail", int(product_id))
        if self._cache is not None and self.models.settings.cache_enabled:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
        row = self.models.catalog.get(int(product_id))
        if row is None:
            raise ResourceNotFoundError(f"Product {product_id} was not found.")
        resp = ProductDetailResponse(**row)
        if self._cache is not None and self.models.settings.cache_enabled:
            self._cache.set(cache_key, resp)
        return resp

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

        cache_key = (self._model_gen(), "similar", int(product_id), int(k), method)
        if self._cache is not None and self.models.settings.cache_enabled:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        if self.tracing is not None and self.tracing.enabled:
            sim_span_ctx = self.tracing.start_span(
                "product.similar",
                attributes={"shopwise.method": method, "shopwise.k": k},
            )
        else:
            from contextlib import nullcontext

            sim_span_ctx = nullcontext()

        t0 = time.perf_counter()
        with sim_span_ctx:
            method_used, neighbors = self.models.get_similar_products(
                product_id=product_id,
                k=k,
                method=method,
            )
        if self.metrics is not None and method_used == "content_based":
            backend_name = (
                self.models.vector_index.config.backend
                if getattr(self.models, "vector_index", None) is not None
                else "exact_matrix"
            )
            self.metrics.ann_search_duration_seconds.labels(backend=backend_name).observe(
                max(0.0, time.perf_counter() - t0)
            )
        catalog = self.models.catalog
        items: list[SimilarProductItem] = []
        for idx, (iid, score) in enumerate(neighbors, start=1):
            row = catalog.get(iid) if catalog else None
            items.append(
                SimilarProductItem(
                    product_id=iid,
                    rank=idx,
                    score=round(float(score), 6),
                    source="item_item_cf" if method_used == "item_item_cf" else "content_based",
                    inferred_category=catalog.categories.get(iid) if catalog else None,
                    product_title=(catalog.titles.get(iid) or None) if catalog else None,
                    price=row.get("price") if row else None,
                    average_rating=row.get("average_rating") if row else None,
                    rating_number=row.get("rating_number") if row else None,
                    image_url=row.get("image_url") if row else None,
                )
            )
        resp = SimilarProductsResponse(
            product_id=int(product_id),
            method_used=method_used,
            similar_products=items,
            count=len(items),
        )
        if self._cache is not None and self.models.settings.cache_enabled:
            self._cache.set(cache_key, resp)
        return resp

    def list_products(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        sort: str = "rating_count",
        limit: int = 24,
        offset: int = 0,
    ) -> ProductListResponse:
        """Browse and search real catalog items strictly from enriched_items.parquet."""
        if not self.models.product_catalog_ready or self.models.catalog is None:
            raise ModelNotReadyError("Product catalog is unavailable.")
        if sort not in {"rating_count", "rating", "price_asc", "price_desc", "title"}:
            raise InvalidRequestError(
                "sort must be one of: rating_count, rating, price_asc, price_desc, title"
            )
        rows, total = self.models.catalog.list_products(
            query=query,
            category=category,
            sort=sort,
            limit=limit,
            offset=offset,
        )
        items = [
            CatalogProductItem(
                product_id=r["product_id"],
                source_item_id=r.get("source_item_id"),
                product_title=r["product_title"],
                inferred_category=r["inferred_category"],
                price=r.get("price"),
                average_rating=r.get("average_rating"),
                rating_number=r.get("rating_number"),
                image_url=r.get("image_url"),
            )
            for r in rows
        ]
        return ProductListResponse(
            items=items,
            total=total,
            offset=offset,
            limit=limit,
            query=(query or "").strip() or None,
            category=category,
            sort=sort,
        )

    def list_categories(self) -> CategoriesResponse:
        """Return actual category names and product counts from the loaded catalog."""
        if not self.models.product_catalog_ready or self.models.catalog is None:
            raise ModelNotReadyError("Product catalog is unavailable.")
        summaries = self.models.catalog.category_summaries()
        return CategoriesResponse(
            categories=[
                CategorySummaryItem(name=name, product_count=count)
                for name, count in summaries
            ],
            total_products=len(self.models.catalog),
        )

    def get_trending_products(
        self,
        *,
        k: int = 12,
        category: str | None = None,
    ) -> TrendingProductsResponse:
        """Return top trending products strictly from PopularityRecommender."""
        if (
            not self.models.product_catalog_ready
            or self.models.catalog is None
            or self.models.popularity_recommender is None
        ):
            raise ModelNotReadyError("Popularity recommender or catalog is unavailable.")
        max_k = self.models.settings.max_k
        if k <= 0 or k > max_k:
            raise InvalidRequestError(f"k must be between 1 and {max_k}")

        pop = self.models.popularity_recommender
        if category is not None:
            ranked_ids = pop._category_rankings.get(category, [])[:k]
            scores_map = pop._category_scores.get(category, {})
        else:
            ranked_ids = pop._ranking[:k]
            scores_map = pop._global_scores

        items: list[TrendingProductItem] = []
        for idx, iid in enumerate(ranked_ids, start=1):
            row = self.models.catalog.get(iid)
            if row is None:
                continue
            items.append(
                TrendingProductItem(
                    product_id=row["product_id"],
                    source_item_id=row.get("source_item_id"),
                    product_title=row["product_title"],
                    inferred_category=row["inferred_category"],
                    price=row.get("price"),
                    average_rating=row.get("average_rating"),
                    rating_number=row.get("rating_number"),
                    image_url=row.get("image_url"),
                    rank=idx,
                    popularity_score=round(float(scores_map.get(iid, 0.0)), 4),
                )
            )
        return TrendingProductsResponse(
            items=items,
            category=category,
            count=len(items),
        )

    def get_sample_users(self, *, limit: int = 8) -> SampleUsersResponse:
        """Return anonymous sample user IDs from training data."""
        if self.models.history_store is None:
            raise ModelNotReadyError("Interaction history store is unavailable.")
        picked, total_users = self.models.history_store.sample_users(limit=limit)
        return SampleUsersResponse(
            users=[
                SampleUserItem(user_id=uid, interaction_count=cnt, segment=seg)
                for uid, cnt, seg in picked
            ],
            total_training_users=total_users,
        )

    def get_user_history(self, *, user_id: int, limit: int = 20) -> UserHistoryResponse:
        """Return recent anonymized training interactions joined with catalog metadata."""
        if self.models.history_store is None or self.models.catalog is None:
            raise ModelNotReadyError("History store or product catalog is unavailable.")
        history = self.models.history_store.get_user_history(int(user_id))
        recent = list(reversed(history))[:limit]
        items: list[UserHistoryItem] = []
        for entry in recent:
            iid = int(entry["item_id"])
            row = self.models.catalog.get(iid)
            ts = entry["event_ts"]
            items.append(
                UserHistoryItem(
                    product_id=iid,
                    product_title=row["product_title"] if row else None,
                    inferred_category=row["inferred_category"] if row else None,
                    price=row.get("price") if row else None,
                    rating=float(entry["rating"]) if entry.get("rating") is not None else None,
                    average_rating=row.get("average_rating") if row else None,
                    rating_number=row.get("rating_number") if row else None,
                    image_url=row.get("image_url") if row else None,
                    event_ts=ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                )
            )
        return UserHistoryResponse(
            user_id=int(user_id),
            items=items,
            total_interactions=len(history),
        )
