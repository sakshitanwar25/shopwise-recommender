from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from src.api.config import ApiSettings
from src.api.exceptions import InferenceTimeoutError
from src.api.services.model_service import ModelService
from src.api.services.recommendation_service import RecommendationService


def get_app_settings(request: Request) -> ApiSettings:
    """Return settings attached to app state."""
    return request.app.state.settings  # type: ignore[no-any-return]


def get_model_service(request: Request) -> ModelService:
    """Return process-wide initialized ModelService."""
    return request.app.state.model_service  # type: ignore[no-any-return]


def get_recommendation_service(request: Request) -> RecommendationService:
    """Return RecommendationService backed by app-state ModelService."""
    return request.app.state.recommendation_service  # type: ignore[no-any-return]


async def run_blocking_inference[T](
    timeout_seconds: float,
    fn: Callable[..., T],
    *args: object,
    **kwargs: object,
) -> T:
    """Run CPU-bound ML work off the event loop with an upper timeout."""
    try:
        return await asyncio.wait_for(
            run_in_threadpool(fn, *args, **kwargs),
            timeout=timeout_seconds,
        )
    except TimeoutError as exc:
        raise InferenceTimeoutError(
            "Recommendation request exceeded configured execution timeout."
        ) from exc
