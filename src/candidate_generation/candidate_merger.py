from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from src.candidate_generation.config import VALID_FUSION_STRATEGIES
from src.candidate_generation.schemas import MergedCandidate, SourceCandidate
from src.candidate_generation.score_fusion import (
    normalize_minmax,
    normalize_rank,
    rrf_score,
)


def merge_candidates(
    candidates_by_source: Mapping[str, Sequence[SourceCandidate]],
    *,
    max_candidates: int = 200,
    fusion_strategy: str = "rrf",
    source_weights: Mapping[str, float] | None = None,
    rrf_k: int = 60,
    seen_items: set[int] | None = None,
    exclude_seen: bool = True,
    allowed_items: set[int] | None = None,
    deduplicate: bool = True,
    item_metadata: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[MergedCandidate]:
    """Deduplicate and merge multi-source candidates while preserving full provenance."""
    if max_candidates <= 0:
        raise ValueError(f"max_candidates must be > 0, got {max_candidates}")
    if fusion_strategy not in VALID_FUSION_STRATEGIES:
        raise ValueError(f"Unsupported fusion_strategy: {fusion_strategy}")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be > 0, got {rrf_k}")

    weights = source_weights or {}
    excluded = seen_items if (exclude_seen and seen_items) else set()

    # Step 1: Filter seen/unavailable items per source and compute normalized source scores.
    per_source_contributions: list[
        tuple[str, SourceCandidate, float]
    ] = []

    for source_name, raw_candidates in candidates_by_source.items():
        if not raw_candidates:
            continue

        source_weight = float(weights.get(source_name, 1.0))
        if source_weight < 0.0:
            raise ValueError(
                f"Negative source weight for '{source_name}': {source_weight}"
            )

        filtered: list[SourceCandidate] = []
        seen_within_source: set[int] = set()
        for cand in raw_candidates:
            if not math.isfinite(cand.score):
                continue
            if cand.item_id in excluded:
                continue
            if allowed_items is not None and cand.item_id not in allowed_items:
                continue
            if deduplicate and cand.item_id in seen_within_source:
                continue
            seen_within_source.add(cand.item_id)
            filtered.append(cand)

        if not filtered:
            continue

        # Sort deterministically by source rank / score to compute dense rank fusion inputs.
        filtered.sort(key=lambda c: (c.rank, -c.score, c.item_id))
        dense_ranks = [idx + 1 for idx in range(len(filtered))]
        raw_scores = [float(c.score) for c in filtered]

        if fusion_strategy == "minmax_weighted":
            norm_scores = normalize_minmax(raw_scores)
            fused_values = [source_weight * s for s in norm_scores]
        elif fusion_strategy == "rank_weighted":
            rank_scores = normalize_rank(dense_ranks, list_size=len(filtered))
            fused_values = [source_weight * s for s in rank_scores]
        elif fusion_strategy == "rrf":
            fused_values = [
                source_weight * rrf_score(rank, rrf_k=rrf_k)
                for rank in dense_ranks
            ]
        else:  # "union": max normalized rank across sources, weighted by source weight
            rank_scores = normalize_rank(dense_ranks, list_size=len(filtered))
            fused_values = [source_weight * s for s in rank_scores]

        for cand, contrib in zip(filtered, fused_values, strict=True):
            per_source_contributions.append((source_name, cand, float(contrib)))

    if not per_source_contributions:
        return []

    # If deduplicate=False, emit each entry directly (still retaining its provenance).
    if not deduplicate:
        non_dedup = [
            MergedCandidate(
                item_id=cand.item_id,
                score=contrib,
                sources=[source_name],
                source_scores={source_name: float(cand.score)},
                source_ranks={source_name: int(cand.rank)},
                metadata=_build_metadata(cand.item_id, [source_name], fusion_strategy, item_metadata),
            )
            for source_name, cand, contrib in per_source_contributions
        ]
        non_dedup.sort(
            key=lambda m: (
                -m.score,
                min(m.source_ranks.values()),
                m.item_id,
            )
        )
        return non_dedup[:max_candidates]

    # Step 2: Merge and deduplicate across sources, preserving all attributions.
    grouped: dict[int, dict[str, Any]] = {}
    for source_name, cand, contrib in per_source_contributions:
        entry = grouped.get(cand.item_id)
        if entry is None:
            grouped[cand.item_id] = {
                "sources": [source_name],
                "source_scores": {source_name: float(cand.score)},
                "source_ranks": {source_name: int(cand.rank)},
                "contributions": [contrib],
            }
        else:
            if source_name not in entry["source_scores"]:
                entry["sources"].append(source_name)
                entry["source_scores"][source_name] = float(cand.score)
                entry["source_ranks"][source_name] = int(cand.rank)
                entry["contributions"].append(contrib)

    merged: list[MergedCandidate] = []
    for item_id, entry in grouped.items():
        if fusion_strategy == "union":
            final_score = max(entry["contributions"])
        else:
            final_score = float(sum(entry["contributions"]))

        merged.append(
            MergedCandidate(
                item_id=item_id,
                score=final_score,
                sources=list(entry["sources"]),
                source_scores=dict(entry["source_scores"]),
                source_ranks=dict(entry["source_ranks"]),
                metadata=_build_metadata(
                    item_id,
                    entry["sources"],
                    fusion_strategy,
                    item_metadata,
                ),
            )
        )

    merged.sort(
        key=lambda m: (
            -m.score,
            -len(m.sources),
            min(m.source_ranks.values()),
            m.item_id,
        )
    )
    return merged[:max_candidates]


def _build_metadata(
    item_id: int,
    sources: Sequence[str],
    fusion_strategy: str,
    item_metadata: Mapping[int, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "source_count": len(sources),
        "fusion_strategy": fusion_strategy,
    }
    if item_metadata is not None and item_id in item_metadata:
        for key, value in item_metadata[item_id].items():
            meta[key] = value
    return meta
