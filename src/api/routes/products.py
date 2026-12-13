from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query, status

from src.api.config import ApiSettings
from src.api.dependencies import (
    get_app_settings,
    get_recommendation_service,
    run_blocking_inference,
)
from src.api.schemas.common import ErrorResponse
from src.api.schemas.products import ProductDetailResponse, SimilarProductsResponse
from src.api.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/products", tags=["products"])


@router.get(
    "/{product_id}",
    response_model=ProductDetailResponse,
    summary="Get product catalog metadata",
    description="Returns stored product title, category, price, ratings, and details from enriched_items.parquet.",
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_product_detail(
    product_id: Annotated[int, Path(gt=0, description="Positive 64-bit product ID.")],
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
) -> ProductDetailResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.get_product_details,
        product_id,
    )


@router.get(
    "/{product_id}/similar",
    response_model=SimilarProductsResponse,
    summary="Retrieve Top-K similar products",
    description="Uses Item-Item CF or MiniLM Content-Based embeddings to retrieve similar products.",
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_similar_products(
    product_id: Annotated[int, Path(gt=0, description="Positive 64-bit product ID.")],
    settings: Annotated[ApiSettings, Depends(get_app_settings)],
    service: Annotated[RecommendationService, Depends(get_recommendation_service)],
    k: Annotated[int, Query(ge=1, le=100, description="Number of similar products.")] = 10,
    method: Annotated[
        Literal["auto", "content", "collaborative"],
        Query(description="Similarity backend ('auto', 'content', or 'collaborative')."),
    ] = "auto",
) -> SimilarProductsResponse:
    return await run_blocking_inference(
        settings.request_timeout_seconds,
        service.get_similar_products,
        product_id=product_id,
        k=k,
        method=method,
    )
