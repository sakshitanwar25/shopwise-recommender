from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from src.candidate_generation.schemas import SourceCandidate


def validate_user_id(user_id: object) -> int:
    """Validate and normalize a user identifier to a non-boolean int."""
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        try:
            if isinstance(user_id, bool) or user_id is None:
                raise TypeError("user_id cannot be None or bool")
            return int(user_id)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid user_id: {user_id!r}") from exc
    return int(user_id)


def validate_k(k: int) -> int:
    """Validate candidate retrieval limit k > 0."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return k


def extract_item_id(row: object) -> int | None:
    """Extract an integer item_id from an int, Mapping, or object attribute."""
    if isinstance(row, bool):
        return None
    if isinstance(row, int):
        return int(row)
    if isinstance(row, Mapping):
        raw_id = row.get("item_id")
        if raw_id is None or isinstance(raw_id, bool):
            return None
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            return None
    raw_attr = getattr(row, "item_id", None)
    if raw_attr is None or isinstance(raw_attr, bool):
        return None
    try:
        return int(raw_attr)
    except (TypeError, ValueError):
        return None


def extract_seen_items(history: Iterable[object] | None) -> set[int]:
    """Collect valid integer item IDs from heterogeneous user history rows."""
    if history is None:
        return set()
    seen: set[int] = set()
    for row in history:
        item_id = extract_item_id(row)
        if item_id is not None:
            seen.add(item_id)
    return seen


def filter_and_rank_scored_items(
    scored_items: Iterable[tuple[int, float]],
    source: str,
    k: int,
    seen_items: set[int] | None = None,
    exclude_seen: bool = True,
    allowed_items: set[int] | None = None,
    preserve_order: bool = False,
) -> list[SourceCandidate]:
    """Sanitize scores, remove seen/unavailable/duplicate items, and assign 1-based ranks."""
    valid: list[tuple[int, float]] = []
    emitted: set[int] = set()
    excluded = seen_items if (exclude_seen and seen_items) else set()

    for raw_item_id, raw_score in scored_items:
        item_id = int(raw_item_id)
        score = float(raw_score)
        if not math.isfinite(score):
            continue
        if item_id in excluded or item_id in emitted:
            continue
        if allowed_items is not None and item_id not in allowed_items:
            continue
        emitted.add(item_id)
        valid.append((item_id, score))

    if not preserve_order:
        # Preserve descending score order with deterministic ascending item_id tie-break.
        valid.sort(key=lambda pair: (-pair[1], pair[0]))

    return [
        SourceCandidate(
            item_id=item_id,
            score=score,
            rank=idx + 1,
            source=source,
        )
        for idx, (item_id, score) in enumerate(valid[:k])
    ]


class CandidateGenerator(ABC):
    """Abstract interface for independent multi-source candidate generators."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def generate(
        self,
        user_id: int,
        k: int = 100,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> list[SourceCandidate]:
        """Generate up to k ranked candidates for one user."""

    def generate_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 100,
        *,
        contexts: Mapping[int, Mapping[str, Any]] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> dict[int, list[SourceCandidate]]:
        """Generate candidates for multiple users preserving input order."""
        validate_k(k)
        results: dict[int, list[SourceCandidate]] = {}
        for raw_uid, history in user_histories.items():
            uid = validate_user_id(raw_uid)
            ctx = contexts.get(uid) if contexts is not None else None
            results[uid] = self.generate(
                user_id=uid,
                k=k,
                history=history,
                context=ctx,
                exclude_seen=exclude_seen,
                allowed_items=allowed_items,
            )
        return results
