from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.schemas.common import ErrorResponse

logger = logging.getLogger(__name__)


class ApiServiceError(Exception):
    """Base exception mapped to structured, non-leaky HTTP error responses."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "internal_error"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code


class InvalidRequestError(ApiServiceError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "invalid_request"


class ResourceNotFoundError(ApiServiceError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "not_found"


class ModelNotReadyError(ApiServiceError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "service_unavailable"


class InferenceTimeoutError(ApiServiceError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_code = "inference_timeout"


class InferenceError(ApiServiceError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "inference_failed"


def _request_id_from_request(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers returning uniform ErrorResponse JSON."""

    @app.exception_handler(ApiServiceError)
    async def _handle_api_error(
        request: Request,
        exc: ApiServiceError,
    ) -> JSONResponse:
        req_id = _request_id_from_request(request)
        if exc.status_code >= 500:
            logger.error(
                "API error (%s) [request_id=%s]: %s",
                exc.error_code,
                req_id,
                exc.message,
            )
        else:
            logger.warning(
                "API client error (%s) [request_id=%s]: %s",
                exc.error_code,
                req_id,
                exc.message,
            )
        payload = ErrorResponse(
            error=exc.error_code,
            message=exc.message,
            request_id=req_id,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        req_id = _request_id_from_request(request)
        details = [
            f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', '')}"
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error="validation_error",
            message="; ".join(details) if details else "Request validation failed",
            request_id=req_id,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        req_id = _request_id_from_request(request)
        logger.exception("Unhandled error [request_id=%s]: %s", req_id, exc)
        payload = ErrorResponse(
            error="internal_server_error",
            message="An unexpected internal error occurred.",
            request_id=req_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )
