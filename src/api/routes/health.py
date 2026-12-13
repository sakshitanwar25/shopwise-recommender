from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from src.api.config import ApiSettings
from src.api.dependencies import get_app_settings, get_model_service
from src.api.schemas.common import HealthResponse, ReadinessResponse
from src.api.services.model_service import ModelService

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
    description="Verifies that Phase 5 candidate generation, Phase 6 ranking, feature extraction, and product catalog are loaded.",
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
        missing_artifacts=list(model_service.missing_artifacts),
        detail=None if ready else model_service.initialization_error,
    )
