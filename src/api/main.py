from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from src.api.config import ApiSettings, get_settings
from src.api.exceptions import register_exception_handlers
from src.api.middleware import RequestLoggingMiddleware
from src.api.routes import (
    health_router,
    products_router,
    recommendations_router,
    users_router,
)
from src.api.security import SecurityMiddleware
from src.api.services import ModelService, RecommendationService
from src.observability import (
    ObservabilityMiddleware,
    ShopWiseMetrics,
    TracingManager,
    get_default_metrics,
)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(
    settings: ApiSettings | None = None,
    *,
    model_service: ModelService | None = None,
    metrics: ShopWiseMetrics | None = None,
    tracing: TracingManager | None = None,
) -> FastAPI:
    """Create and configure the ShopWise FastAPI serving application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    resolved_metrics = metrics or get_default_metrics()
    resolved_tracing = tracing or TracingManager(
        enabled=cfg.otel_enabled,
        service_name=cfg.service_name,
        service_version=cfg.service_version,
        exporter_endpoint=cfg.otel_exporter_endpoint,
        sample_ratio=cfg.otel_sample_ratio,
    )
    resolved_model_service = model_service or ModelService(cfg)
    recommendation_service = RecommendationService(
        resolved_model_service,
        metrics=resolved_metrics,
        tracing=resolved_tracing,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger = logging.getLogger(__name__)
        logger.info("Starting %s v%s", cfg.service_name, cfg.service_version)
        if cfg.load_models_on_startup and model_service is None:
            await run_in_threadpool(resolved_model_service.load_models)
        resolved_metrics.refresh_runtime_gauges(
            model_ready=resolved_model_service.is_ready,
            ann_ready=getattr(resolved_model_service, "ann_index_ready", False),
        )
        yield
        recommendation_service.invalidate_cache()
        if model_service is None:
            resolved_model_service.shutdown()
        if tracing is None:
            resolved_tracing.shutdown()
        logger.info("Shutdown complete for %s", cfg.service_name)

    app = FastAPI(
        title="ShopWise Recommender API",
        description=(
            "Production-oriented personalized product recommendation API powered by "
            "Phase 5 multi-source candidate generation, Phase 6 Learning-to-Rank, and "
            "Phase 8 ANN retrieval & observability."
        ),
        version=cfg.service_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = cfg
    app.state.model_service = resolved_model_service
    app.state.recommendation_service = recommendation_service
    app.state.metrics = resolved_metrics
    app.state.tracing = resolved_tracing

    # LIFO wrapping order: CORS -> RequestLogging -> Observability -> Security -> Router
    app.add_middleware(
        SecurityMiddleware,
        settings=cfg,
        metrics=resolved_metrics,
    )
    app.add_middleware(
        ObservabilityMiddleware,
        metrics=resolved_metrics,
        tracing=resolved_tracing,
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID", cfg.api_key_header],
    )

    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(recommendations_router)
    app.include_router(products_router)
    app.include_router(users_router)

    return app


app = create_app()
