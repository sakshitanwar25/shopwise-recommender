from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    """Environment-driven settings for the ShopWise Recommendation API."""

    model_config = SettingsConfigDict(
        env_prefix="SHOPWISE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "shopwise-recommender"
    service_version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # Security & CORS defaults (local/development safe; restrict before public exposure)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Request validation & concurrency bounds
    max_k: int = 100
    max_batch_size: int = 100
    default_pool_size: int = 200
    request_timeout_seconds: float = 30.0
    cold_start_policy: str = "preserve_phase5"

    # Artifact & dataset paths (configurable via environment; never via client input)
    train_path: Path = Path("data/processed/train_interactions.parquet")
    items_path: Path = Path("data/processed/enriched_items.parquet")
    raw_metadata_path: Path = Path("data/raw/meta_All_Beauty.jsonl.gz")
    embeddings_path: Path = Path("data/processed/item_embeddings_v2.parquet")
    item_item_cf_dir: Path = Path("data/models/item_item_cf")
    implicit_als_dir: Path = Path("data/models/implicit_als")
    ranker_dir: Path = Path("data/models/best_ranker")
    ann_index_dir: Path = Path("data/models/ann_index")
    use_weighted_linear_ranker: bool = False

    # Phase 8 ANN retrieval & inference caching
    use_ann_index: bool = True
    cache_enabled: bool = True
    cache_max_entries: int = 1024
    cache_ttl_seconds: float = 300.0

    # Phase 8 Observability (Prometheus & OpenTelemetry)
    metrics_enabled: bool = True
    otel_enabled: bool = False
    otel_exporter_endpoint: str | None = None
    otel_sample_ratio: float = 1.0

    # Phase 8 Security & Rate Limiting
    api_auth_enabled: bool = False
    api_key: str | None = None
    api_key_header: str = "X-API-Key"
    rate_limit_enabled: bool = False
    rate_limit_per_minute: int = 120
    rate_limit_window_seconds: int = 60
    max_request_body_bytes: int = 1_048_576

    # Lifecycle toggles
    load_models_on_startup: bool = True

    @field_validator(
        "max_k",
        "max_batch_size",
        "default_pool_size",
        "cache_max_entries",
        "rate_limit_per_minute",
        "rate_limit_window_seconds",
        "max_request_body_bytes",
    )
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Limit configuration values must be positive integers")
        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def _positive_timeout(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("request_timeout_seconds must be greater than 0")
        return value

    @field_validator("cold_start_policy")
    @classmethod
    def _valid_cold_start_policy(cls, value: str) -> str:
        if value not in {"preserve_phase5", "apply_ranker"}:
            raise ValueError(
                "cold_start_policy must be 'preserve_phase5' or 'apply_ranker'"
            )
        return value


@lru_cache(maxsize=1)
def get_settings() -> ApiSettings:
    """Return cached process-wide API configuration."""
    return ApiSettings()
