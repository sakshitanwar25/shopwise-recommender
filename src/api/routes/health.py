from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status

from src.api.config import ApiSettings
from src.api.dependencies import get_app_settings, get_model_service
from src.api.schemas.common import HealthResponse, ReadinessResponse
from src.api.services.model_service import ModelService
from src.observability.metrics import ShopWiseMetrics, get_default_metrics

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service liveness probe",
    description="Lightweight process check confirming the FastAPI server is running.",
)
async def health_check(
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=settings.service_name,
        version=settings.service_version,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="ML model and artifact readiness probe",
    description="Verifies that Phase 5 candidate generation, Phase 6 ranking, feature extraction, product catalog, and vector retrieval are loaded.",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadinessResponse,
            "description": "One or more ML components are unavailable or missing.",
        }
    },
)
async def readiness_check(
    response: Response,
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> ReadinessResponse:
    ready = model_service.is_ready
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    ann_status = (
        "ready"
        if getattr(model_service, "ann_index_ready", False)
        else (
            "exact_fallback"
            if model_service.content_recommender is not None
            else "unavailable"
        )
    )

    return ReadinessResponse(
        status="ready" if ready else "unavailable",
        candidate_generator=(
            "ready" if model_service.candidate_generator_ready else "unavailable"
        ),
        ranking_model="ready" if model_service.ranking_model_ready else "unavailable",
        feature_extractor=(
            "ready" if model_service.feature_extractor_ready else "unavailable"
        ),
        product_catalog=(
            "ready" if model_service.product_catalog_ready else "unavailable"
        ),
        ann_index=ann_status,
        missing_artifacts=list(model_service.missing_artifacts),
        detail=None if ready else model_service.initialization_error,
    )


@router.get(
    "/metrics",
    summary="Prometheus metrics exposition endpoint",
    include_in_schema=True,
)
async def prometheus_metrics(
    request: Request,
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> Response:
    if not settings.metrics_enabled:
        return Response(status_code=status.HTTP_404_NOT_FOUND, content="Metrics disabled")
    metrics: ShopWiseMetrics = getattr(request.app.state, "metrics", None) or get_default_metrics()
    metrics.refresh_runtime_gauges(
        model_ready=model_service.is_ready,
        ann_ready=getattr(model_service, "ann_index_ready", False),
    )
    payload, content_type = metrics.render_latest()
    return Response(content=payload, media_type=content_type)
