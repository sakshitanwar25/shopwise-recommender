from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Lightweight liveness status response."""

    status: str = Field(default="healthy", examples=["healthy"])
    service: str = Field(examples=["shopwise-recommender"])
    version: str = Field(examples=["0.1.0"])


class ReadinessResponse(BaseModel):
    """Detailed readiness check across Phase 5-8 model components."""

    status: str = Field(examples=["ready", "unavailable"])
    candidate_generator: str = Field(examples=["ready", "unavailable"])
    ranking_model: str = Field(examples=["ready", "unavailable"])
    feature_extractor: str = Field(examples=["ready", "unavailable"])
    product_catalog: str = Field(examples=["ready", "unavailable"])
    ann_index: str = Field(default="unavailable", examples=["ready", "exact_fallback", "unavailable"])
    missing_artifacts: list[str] = Field(default_factory=list)
    detail: str | None = None


class ErrorResponse(BaseModel):
    """Safe structured public error payload."""

    error: str = Field(examples=["validation_error"])
    message: str = Field(examples=["Invalid user identifier or request parameters."])
    request_id: str | None = Field(default=None)
