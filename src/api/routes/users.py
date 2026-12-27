from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from src.api.config import ApiSettings
from src.api.dependencies import (
    get_app_settings,
    get_recommendation_service,
    run_blocking_inference,
)
from src.api.schemas.common import ErrorResponse
from src.api.schemas.recommendations import SampleUsersResponse, UserHistoryResponse
from src.api.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/users", tags=["users"])


@router.get(
    "/sample",
    response_model=SampleUsersResponse,
    summary="List anonymous sample dataset user IDs",
    description="Returns deterministic anonymous numeric user IDs across activity levels from training data for testing personalization.",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_sample_users(
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
    limit: Annotated[int, Query(ge=1, le=20, description="Maximum sample users to return.")] = 8,
) -> SampleUsersResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.get_sample_users,
        limit=limit,
    )


@router.get(
    "/{user_id}/history",
    response_model=UserHistoryResponse,
    summary="Get recent anonymized training interactions for a user",
    description="Returns past review interactions from the training split joined with catalog metadata.",
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_user_history(
    user_id: Annotated[int, Path(gt=0, description="Positive 64-bit user ID.")],
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
    limit: Annotated[int, Query(ge=1, le=50, description="Maximum recent items to return.")] = 20,
) -> UserHistoryResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.get_user_history,
        user_id=user_id,
        limit=limit,
    )
