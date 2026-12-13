from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class SourceCandidate:
    """Single item candidate retrieved by one candidate generator source."""

    item_id: int
    score: float
    rank: int
    source: str


@dataclass(slots=True)
class MergedCandidate:
    """Deduplicated candidate item preserving full source provenance."""

    item_id: int
    score: float
    sources: list[str]
    source_scores: dict[str, float]
    source_ranks: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SourceExecutionInfo:
    """Execution telemetry and error record for one candidate source."""

    source: str
    status: str  # "ok", "empty", "failed", "skipped"
    num_candidates: int
    latency_ms: float
    error: str | None = None


@dataclass
class CandidateGenerationResult:
    """Unified output of multi-source candidate generation for one user."""

    user_id: int
    candidates: list[MergedCandidate]
    source_info: dict[str, SourceExecutionInfo]
    used_fallback: bool
    fallback_source: str | None
    total_raw_candidates: int
    total_unique_candidates: int
    total_latency_ms: float
