from src.api.schemas.common import ErrorResponse, HealthResponse, ReadinessResponse
from src.api.schemas.products import (
    ProductDetailResponse,
    SimilarProductItem,
    SimilarProductsResponse,
)
from src.api.schemas.recommendations import (
    BatchRecommendationItemResult,
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    RecommendationRequest,
    RecommendationResponse,
    RecommendedProduct,
)

__all__ = [
    "BatchRecommendationItemResult",
    "BatchRecommendationRequest",
    "BatchRecommendationResponse",
    "ErrorResponse",
    "HealthResponse",
    "ProductDetailResponse",
    "ReadinessResponse",
    "RecommendationRequest",
    "RecommendationResponse",
    "RecommendedProduct",
    "SimilarProductItem",
    "SimilarProductsResponse",
]
