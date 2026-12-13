from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_FUSION_STRATEGIES: frozenset[str] = frozenset(
    {"rrf", "minmax_weighted", "rank_weighted", "union"}
)
VALID_FAILURE_POLICIES: frozenset[str] = frozenset({"fail_fast", "isolate"})
DEFAULT_SOURCE_ORDER: tuple[str, ...] = (
    "popularity",
    "content_based",
    "item_item_cf",
    "implicit_als",
)


@dataclass
class SourceConfig:
    """Per-source candidate retrieval settings."""

    enabled: bool = True
    top_n: int = 100
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.top_n <= 0:
            raise ValueError(f"top_n must be greater than 0, got {self.top_n}")
        if self.weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {self.weight}")


def default_sources_config() -> dict[str, SourceConfig]:
    """Return the default configuration for all standard candidate sources."""
    return {name: SourceConfig() for name in DEFAULT_SOURCE_ORDER}


@dataclass
class CandidatePoolConfig:
    """Configuration controlling multi-source candidate generation and merging."""

    sources: dict[str, SourceConfig] = field(default_factory=default_sources_config)
    max_candidates: int = 200
    fusion_strategy: str = "rrf"
    rrf_k: int = 60
    exclude_seen: bool = True
    deduplicate: bool = True
    failure_policy: str = "isolate"
    enable_fallback: bool = True
    fallback_source: str = "popularity"
    min_candidates_before_fallback: int = 1
    available_items: set[int] | None = None

    def __post_init__(self) -> None:
        if self.max_candidates <= 0:
            raise ValueError(
                f"max_candidates must be greater than 0, got {self.max_candidates}"
            )
        if self.fusion_strategy not in VALID_FUSION_STRATEGIES:
            raise ValueError(
                f"Unsupported fusion_strategy '{self.fusion_strategy}'. "
                f"Expected one of {sorted(VALID_FUSION_STRATEGIES)}"
            )
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be greater than 0, got {self.rrf_k}")
        if self.failure_policy not in VALID_FAILURE_POLICIES:
            raise ValueError(
                f"Unsupported failure_policy '{self.failure_policy}'. "
                f"Expected one of {sorted(VALID_FAILURE_POLICIES)}"
            )
        if self.min_candidates_before_fallback < 0:
            raise ValueError(
                "min_candidates_before_fallback must be non-negative"
            )

        normalized_sources: dict[str, SourceConfig] = {}
        for name, cfg in self.sources.items():
            if isinstance(cfg, SourceConfig):
                normalized_sources[name] = cfg
            elif isinstance(cfg, Mapping):
                normalized_sources[name] = SourceConfig(
                    enabled=bool(cfg.get("enabled", True)),
                    top_n=int(cfg.get("top_n", 100)),
                    weight=float(cfg.get("weight", 1.0)),
                )
            else:
                raise TypeError(
                    f"Source config for '{name}' must be SourceConfig or Mapping"
                )
        self.sources = normalized_sources

        if self.available_items is not None:
            self.available_items = {int(iid) for iid in self.available_items}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CandidatePoolConfig:
        """Build a validated CandidatePoolConfig from a plain mapping."""
        raw_sources = raw.get("sources")
        sources = (
            {
                str(name): SourceConfig(
                    enabled=bool(cfg.get("enabled", True)),
                    top_n=int(cfg.get("top_n", 100)),
                    weight=float(cfg.get("weight", 1.0)),
                )
                for name, cfg in raw_sources.items()
            }
            if isinstance(raw_sources, Mapping)
            else default_sources_config()
        )
        available = raw.get("available_items")
        return cls(
            sources=sources,
            max_candidates=int(raw.get("max_candidates", 200)),
            fusion_strategy=str(raw.get("fusion_strategy", "rrf")),
            rrf_k=int(raw.get("rrf_k", 60)),
            exclude_seen=bool(raw.get("exclude_seen", True)),
            deduplicate=bool(raw.get("deduplicate", True)),
            failure_policy=str(raw.get("failure_policy", "isolate")),
            enable_fallback=bool(raw.get("enable_fallback", True)),
            fallback_source=str(raw.get("fallback_source", "popularity")),
            min_candidates_before_fallback=int(
                raw.get("min_candidates_before_fallback", 1)
            ),
            available_items=(
                {int(x) for x in available} if available is not None else None
            ),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> CandidatePoolConfig:
        """Load configuration from a YAML file."""
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise TypeError(f"Expected mapping in YAML config: {path}")
        return cls.from_dict(loaded)
