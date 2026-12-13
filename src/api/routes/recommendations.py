from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from src.api.config import ApiSettings
from src.api.dependencies import (
    get_app_settings,
    get_recommendation_service,
    run_blocking_inference,
)
from src.api.exceptions import InvalidRequestError
from src.api.schemas.common import ErrorResponse
from src.api.schemas.recommendations import (
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    RecommendationRequest,
    RecommendationResponse,
    _validate_category_filter,
)
from src.api.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get(
    "/{user_id}",
    response_model=RecommendationResponse,
    summary="Get Top-K recommendations for a user",
    description="Retrieves multi-source Phase 5 candidates and re-orders them using the Phase 6 Learning-to-Rank engine.",
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_user_recommendations(
    user_id: Annotated[int, Path(gt=0, description="Positive 64-bit user ID.")],
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
    k: Annotated[int, Query(ge=1, le=100, description="Number of recommendations.")] = 10,
    exclude_seen: Annotated[bool, Query(description="Exclude seen training items.")] = True,
    category: Annotated[str | None, Query(description="Optional category filter.")] = None,
    include_scores: Annotated[bool, Query(description="Include ranker scores.")] = True,
) -> RecommendationResponse:
    try:
        normalized_category = _validate_category_filter(category)
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc

    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.recommend_for_user,
        user_id=user_id,
        k=k,
        exclude_seen=exclude_seen,
        category=normalized_category,
        include_scores=include_scores,
    )


@router.post(
    "",
    response_model=RecommendationResponse,
    summary="Generate Top-K recommendations from a structured POST body",
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def post_recommendations(
    payload: RecommendationRequest,
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
) -> RecommendationResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.recommend_for_user,
        user_id=payload.user_id,
        k=payload.k,
        exclude_seen=payload.exclude_seen,
        category=payload.category,
        include_scores=payload.include_scores,
    )


@router.post(
    "/batch",
    response_model=BatchRecommendationResponse,
    summary="Generate Top-K recommendations for a bounded batch of users",
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def post_batch_recommendations(
    payload: BatchRecommendationRequest,
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
) -> BatchRecommendationResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.recommend_batch,
        user_ids=payload.user_ids,
        k=payload.k,
        exclude_seen=payload.exclude_seen,
        category=payload.category,
        include_scores=payload.include_scores,
    )
