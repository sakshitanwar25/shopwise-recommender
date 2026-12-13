from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

VALID_REQUEST_CATEGORIES: frozenset[str] = frozenset(
    {
        "Beauty Tools & Accessories",
        "Eye Makeup",
        "Fragrance & Deodorants",
        "Hair Care & Styling",
        "Hair Removal",
        "Makeup",
        "Nail Care",
        "Other",
        "Personal Care",
        "Skin Care",
    }
)


def _validate_positive_id(value: int, field_name: str = "user_id") -> int:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field_name} must be a positive 64-bit integer")
    return int(value)


def _validate_category_filter(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned not in VALID_REQUEST_CATEGORIES:
        raise ValueError(
            f"Unsupported category '{cleaned}'. Valid categories: {sorted(VALID_REQUEST_CATEGORIES)}"
        )
    return cleaned


class RecommendationRequest(BaseModel):
    """Structured request body for single-user POST /recommendations."""

    user_id: int = Field(
        ...,
        gt=0,
        description="Deterministic positive 64-bit integer user identifier.",
        examples=[6539664766453423612],
    )
    k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of top ranked products to return.",
        examples=[10],
    )
    exclude_seen: bool = Field(
        default=True,
        description="Whether to exclude products in the user's training history.",
    )
    category: str | None = Field(
        default=None,
        description="Optional ShopWise taxonomy category filter.",
        examples=["Skin Care"],
    )
    include_scores: bool = Field(
        default=True,
        description="Whether to include predicted ranking scores in the response.",
    )

    @field_validator("user_id")
    @classmethod
    def _check_uid(cls, value: int) -> int:
        return _validate_positive_id(value, "user_id")

    @field_validator("category")
    @classmethod
    def _check_cat(cls, value: str | None) -> str | None:
        return _validate_category_filter(value)


class RecommendedProduct(BaseModel):
    """Single recommended product returned in recommendation responses."""

    product_id: int = Field(examples=[7346721224331189290])
    rank: int = Field(ge=1, examples=[1])
    score: float | None = Field(default=None, examples=[0.8421])
    sources: list[str] = Field(
        default_factory=list,
        examples=[["content_based", "popularity"]],
    )
    inferred_category: str | None = Field(default=None, examples=["Skin Care"])
    product_title: str | None = Field(
        default=None,
        examples=["Patanjali Moisturizer Cream - Pack of 2"],
    )


class RecommendationResponse(BaseModel):
    """Top-K personalized recommendations and lightweight execution metadata."""

    user_id: int = Field(examples=[6539664766453423612])
    recommendations: list[RecommendedProduct]
    count: int = Field(ge=0, examples=[10])
    used_fallback: bool = Field(default=False)
    fallback_reason: str | None = Field(default=None)
    latency_ms: float = Field(ge=0.0, examples=[22.4])


class BatchRecommendationRequest(BaseModel):
    """Batch recommendation request across multiple users."""

    user_ids: list[int] = Field(
        ...,
        min_length=1,
        description="Non-empty list of positive integer user IDs.",
        examples=[[12345, 67890]],
    )
    k: int = Field(default=10, ge=1, le=100)
    exclude_seen: bool = Field(default=True)
    category: str | None = Field(default=None)
    include_scores: bool = Field(default=True)

    @field_validator("user_ids")
    @classmethod
    def _check_user_ids(cls, values: list[int]) -> list[int]:
        return [_validate_positive_id(v, "user_ids[]") for v in values]

    @field_validator("category")
    @classmethod
    def _check_cat(cls, value: str | None) -> str | None:
        return _validate_category_filter(value)


class BatchRecommendationItemResult(BaseModel):
    """Per-user outcome within a batch response."""

    user_id: int
    status: str = Field(examples=["ok", "error"])
    recommendations: list[RecommendedProduct] = Field(default_factory=list)
    count: int = Field(default=0, ge=0)
    used_fallback: bool = Field(default=False)
    fallback_reason: str | None = Field(default=None)
    error: str | None = Field(default=None)


class BatchRecommendationResponse(BaseModel):
    """Response container mapping every requested user to recommendations or errors."""

    results: list[BatchRecommendationItemResult]
    total_users: int = Field(ge=0)
    succeeded_users: int = Field(ge=0)
    failed_users: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0.0)
