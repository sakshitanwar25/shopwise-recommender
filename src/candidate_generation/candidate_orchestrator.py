from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from src.candidate_generation.base import (
    CandidateGenerator,
    extract_seen_items,
    validate_user_id,
)
from src.candidate_generation.candidate_merger import merge_candidates
from src.candidate_generation.config import CandidatePoolConfig, SourceConfig
from src.candidate_generation.schemas import (
    CandidateGenerationResult,
    MergedCandidate,
    SourceCandidate,
    SourceExecutionInfo,
)

logger = logging.getLogger(__name__)


class CandidateGenerationOrchestrator:
    """Orchestrates multi-source retrieval, deduplication, score fusion, and fallback."""

    def __init__(
        self,
        generators: Mapping[str, CandidateGenerator],
        config: CandidatePoolConfig | None = None,
        *,
        item_metadata: Mapping[int, Mapping[str, Any]] | None = None,
        fallback_generator: CandidateGenerator | None = None,
    ) -> None:
        if not generators and fallback_generator is None:
            raise ValueError("At least one candidate generator must be provided")

        self.generators: dict[str, CandidateGenerator] = dict(generators)
        self.config = config or CandidatePoolConfig()
        self.item_metadata = dict(item_metadata) if item_metadata is not None else None
        self.fallback_generator = fallback_generator

    def _resolve_fallback_generator(self, cfg: CandidatePoolConfig) -> CandidateGenerator | None:
        if self.fallback_generator is not None:
            return self.fallback_generator
        return self.generators.get(cfg.fallback_source)

    def _resolve_source_config(
        self,
        source_name: str,
        cfg: CandidatePoolConfig,
    ) -> SourceConfig:
        if source_name in cfg.sources:
            return cfg.sources[source_name]
        return SourceConfig(enabled=True, top_n=cfg.max_candidates, weight=1.0)

    def _ordered_sources(self, cfg: CandidatePoolConfig) -> list[str]:
        ordered: list[str] = []
        for name in cfg.sources:
            if name in self.generators:
                ordered.append(name)
        for name in self.generators:
            if name not in cfg.sources:
                ordered.append(name)
        return ordered

    def generate_for_user(
        self,
        user_id: int,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        config_override: CandidatePoolConfig | None = None,
    ) -> CandidateGenerationResult:
        """Retrieve and merge multi-source candidates for a single user."""
        uid = validate_user_id(user_id)
        cfg = config_override or self.config
        start_total = time.perf_counter()

        seen_items = extract_seen_items(history)
        source_info: dict[str, SourceExecutionInfo] = {}
        candidates_by_source: dict[str, list[SourceCandidate]] = {}
        source_weights: dict[str, float] = {}
        total_raw = 0

        for source_name in self._ordered_sources(cfg):
            src_cfg = self._resolve_source_config(source_name, cfg)
            source_weights[source_name] = src_cfg.weight
            if not src_cfg.enabled:
                source_info[source_name] = SourceExecutionInfo(
                    source=source_name,
                    status="skipped",
                    num_candidates=0,
                    latency_ms=0.0,
                )
                continue

            generator = self.generators[source_name]
            t0 = time.perf_counter()
            try:
                retrieved = generator.generate(
                    user_id=uid,
                    k=src_cfg.top_n,
                    history=history,
                    context=context,
                    exclude_seen=cfg.exclude_seen,
                    allowed_items=cfg.available_items,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                candidates_by_source[source_name] = retrieved
                total_raw += len(retrieved)
                source_info[source_name] = SourceExecutionInfo(
                    source=source_name,
                    status="ok" if retrieved else "empty",
                    num_candidates=len(retrieved),
                    latency_ms=elapsed_ms,
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if cfg.failure_policy == "fail_fast":
                    raise
                logger.warning(
                    "Candidate source '%s' failed for user %s: %s",
                    source_name,
                    uid,
                    exc,
                )
                source_info[source_name] = SourceExecutionInfo(
                    source=source_name,
                    status="failed",
                    num_candidates=0,
                    latency_ms=elapsed_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )

        merged = merge_candidates(
            candidates_by_source,
            max_candidates=cfg.max_candidates,
            fusion_strategy=cfg.fusion_strategy,
            source_weights=source_weights,
            rrf_k=cfg.rrf_k,
            seen_items=seen_items,
            exclude_seen=cfg.exclude_seen,
            allowed_items=cfg.available_items,
            deduplicate=cfg.deduplicate,
            item_metadata=self.item_metadata,
        )

        used_fallback = False
        fallback_source_name: str | None = None

        if cfg.enable_fallback and len(merged) < cfg.min_candidates_before_fallback:
            fb_gen = self._resolve_fallback_generator(cfg)
            if fb_gen is not None:
                fb_name = fb_gen.name
                existing_ids = {c.item_id for c in merged}
                needed = cfg.max_candidates - len(merged)
                if needed > 0:
                    t0 = time.perf_counter()
                    try:
                        # Request enough items to compensate for already-selected ones.
                        fb_k = min(
                            cfg.max_candidates + len(existing_ids),
                            max(needed + len(existing_ids), needed),
                        )
                        fb_cands = fb_gen.generate(
                            user_id=uid,
                            k=fb_k,
                            history=history,
                            context=context,
                            exclude_seen=cfg.exclude_seen,
                            allowed_items=cfg.available_items,
                        )
                        fb_elapsed = (time.perf_counter() - t0) * 1000.0
                        if fb_name not in candidates_by_source:
                            source_info[f"{fb_name}_fallback"] = SourceExecutionInfo(
                                source=fb_name,
                                status="ok" if fb_cands else "empty",
                                num_candidates=len(fb_cands),
                                latency_ms=fb_elapsed,
                            )
                        fb_merged = _merge_fallback_candidates(
                            fb_name=fb_name,
                            fb_cands=fb_cands,
                            existing_merged=merged,
                            seen_items=seen_items,
                            cfg=cfg,
                            weight=self._resolve_source_config(fb_name, cfg).weight,
                            item_metadata=self.item_metadata,
                        )
                        if fb_merged:
                            used_fallback = True
                            fallback_source_name = fb_name
                            total_raw += len(fb_merged)
                            merged.extend(fb_merged)
                    except Exception as exc:
                        fb_elapsed = (time.perf_counter() - t0) * 1000.0
                        if cfg.failure_policy == "fail_fast":
                            raise
                        logger.warning(
                            "Fallback source '%s' failed for user %s: %s",
                            fb_name,
                            uid,
                            exc,
                        )
                        source_info[f"{fb_name}_fallback"] = SourceExecutionInfo(
                            source=fb_name,
                            status="failed",
                            num_candidates=0,
                            latency_ms=fb_elapsed,
                            error=f"{type(exc).__name__}: {exc}",
                        )

        total_elapsed_ms = (time.perf_counter() - start_total) * 1000.0
        unique_count = len({c.item_id for c in merged})
        return CandidateGenerationResult(
            user_id=uid,
            candidates=merged[: cfg.max_candidates],
            source_info=source_info,
            used_fallback=used_fallback,
            fallback_source=fallback_source_name,
            total_raw_candidates=total_raw,
            total_unique_candidates=unique_count,
            total_latency_ms=total_elapsed_ms,
        )

    def generate_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        *,
        contexts: Mapping[int, Mapping[str, Any]] | None = None,
        config_override: CandidatePoolConfig | None = None,
    ) -> dict[int, CandidateGenerationResult]:
        """Generate multi-source candidate pools for a batch of users."""
        cfg = config_override or self.config
        if not user_histories:
            return {}

        ordered_users = [validate_user_id(raw_uid) for raw_uid in user_histories]
        normalized_histories: dict[int, Sequence[object]] = {
            validate_user_id(raw_uid): hist
            for raw_uid, hist in user_histories.items()
        }
        seen_by_user: dict[int, set[int]] = {
            uid: extract_seen_items(hist)
            for uid, hist in normalized_histories.items()
        }

        per_source_batch: dict[str, dict[int, list[SourceCandidate]]] = {}
        source_info_by_user: dict[int, dict[str, SourceExecutionInfo]] = {
            uid: {} for uid in ordered_users
        }
        source_weights: dict[str, float] = {}
        source_timings_ms: dict[str, float] = {}

        for source_name in self._ordered_sources(cfg):
            src_cfg = self._resolve_source_config(source_name, cfg)
            source_weights[source_name] = src_cfg.weight
            if not src_cfg.enabled:
                for uid in ordered_users:
                    source_info_by_user[uid][source_name] = SourceExecutionInfo(
                        source=source_name,
                        status="skipped",
                        num_candidates=0,
                        latency_ms=0.0,
                    )
                continue

            generator = self.generators[source_name]
            t0 = time.perf_counter()
            try:
                batch_out = generator.generate_batch(
                    user_histories=normalized_histories,
                    k=src_cfg.top_n,
                    contexts=contexts,
                    exclude_seen=cfg.exclude_seen,
                    allowed_items=cfg.available_items,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                source_timings_ms[source_name] = elapsed_ms
                per_user_ms = elapsed_ms / max(len(ordered_users), 1)
                per_source_batch[source_name] = batch_out
                for uid in ordered_users:
                    cands = batch_out.get(uid, [])
                    source_info_by_user[uid][source_name] = SourceExecutionInfo(
                        source=source_name,
                        status="ok" if cands else "empty",
                        num_candidates=len(cands),
                        latency_ms=per_user_ms,
                    )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if cfg.failure_policy == "fail_fast":
                    raise
                logger.warning("Batch source '%s' failed: %s", source_name, exc)
                per_user_ms = elapsed_ms / max(len(ordered_users), 1)
                for uid in ordered_users:
                    source_info_by_user[uid][source_name] = SourceExecutionInfo(
                        source=source_name,
                        status="failed",
                        num_candidates=0,
                        latency_ms=per_user_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )

        results: dict[int, CandidateGenerationResult] = {}
        fallback_users: list[int] = []
        preliminary: dict[int, tuple[list[Any], int]] = {}

        for uid in ordered_users:
            t_merge = time.perf_counter()
            user_source_cands = {
                src: batch_map.get(uid, [])
                for src, batch_map in per_source_batch.items()
            }
            total_raw = sum(len(v) for v in user_source_cands.values())
            merged = merge_candidates(
                user_source_cands,
                max_candidates=cfg.max_candidates,
                fusion_strategy=cfg.fusion_strategy,
                source_weights=source_weights,
                rrf_k=cfg.rrf_k,
                seen_items=seen_by_user[uid],
                exclude_seen=cfg.exclude_seen,
                allowed_items=cfg.available_items,
                deduplicate=cfg.deduplicate,
                item_metadata=self.item_metadata,
            )
            preliminary[uid] = (merged, total_raw)
            if cfg.enable_fallback and len(merged) < cfg.min_candidates_before_fallback:
                fallback_users.append(uid)
            else:
                merge_ms = (time.perf_counter() - t_merge) * 1000.0
                src_ms = sum(info.latency_ms for info in source_info_by_user[uid].values())
                results[uid] = CandidateGenerationResult(
                    user_id=uid,
                    candidates=merged[: cfg.max_candidates],
                    source_info=source_info_by_user[uid],
                    used_fallback=False,
                    fallback_source=None,
                    total_raw_candidates=total_raw,
                    total_unique_candidates=len({c.item_id for c in merged}),
                    total_latency_ms=src_ms + merge_ms,
                )

        if fallback_users:
            fb_gen = self._resolve_fallback_generator(cfg)
            if fb_gen is not None:
                fb_name = fb_gen.name
                fb_histories = {uid: normalized_histories[uid] for uid in fallback_users}
                fb_contexts = (
                    {uid: contexts[uid] for uid in fallback_users if uid in contexts}
                    if contexts is not None
                    else None
                )
                fb_k = min(
                    cfg.max_candidates + max(
                        (len(preliminary[uid][0]) for uid in fallback_users), default=0
                    ),
                    cfg.max_candidates * 2,
                )
                t_fb = time.perf_counter()
                try:
                    fb_batch = fb_gen.generate_batch(
                        user_histories=fb_histories,
                        k=fb_k,
                        contexts=fb_contexts,
                        exclude_seen=cfg.exclude_seen,
                        allowed_items=cfg.available_items,
                    )
                    fb_per_user_ms = (
                        (time.perf_counter() - t_fb) * 1000.0 / max(len(fallback_users), 1)
                    )
                    for uid in fallback_users:
                        merged, total_raw = preliminary[uid]
                        fb_cands = fb_batch.get(uid, [])
                        fb_merged = _merge_fallback_candidates(
                            fb_name=fb_name,
                            fb_cands=fb_cands,
                            existing_merged=merged,
                            seen_items=seen_by_user[uid],
                            cfg=cfg,
                            weight=self._resolve_source_config(fb_name, cfg).weight,
                            item_metadata=self.item_metadata,
                        )
                        used_fb = bool(fb_merged)
                        fb_src_used: str | None = fb_name if used_fb else None
                        if fb_merged:
                            total_raw += len(fb_merged)
                            merged.extend(fb_merged)
                        if fb_name not in per_source_batch:
                            source_info_by_user[uid][f"{fb_name}_fallback"] = SourceExecutionInfo(
                                source=fb_name,
                                status="ok" if fb_cands else "empty",
                                num_candidates=len(fb_cands),
                                latency_ms=fb_per_user_ms,
                            )
                        src_ms = sum(info.latency_ms for info in source_info_by_user[uid].values())
                        results[uid] = CandidateGenerationResult(
                            user_id=uid,
                            candidates=merged[: cfg.max_candidates],
                            source_info=source_info_by_user[uid],
                            used_fallback=used_fb,
                            fallback_source=fb_src_used,
                            total_raw_candidates=total_raw,
                            total_unique_candidates=len({c.item_id for c in merged}),
                            total_latency_ms=src_ms,
                        )
                except Exception as exc:
                    fb_per_user_ms = (
                        (time.perf_counter() - t_fb) * 1000.0 / max(len(fallback_users), 1)
                    )
                    if cfg.failure_policy == "fail_fast":
                        raise
                    logger.warning("Batch fallback source '%s' failed: %s", fb_name, exc)
                    for uid in fallback_users:
                        merged, total_raw = preliminary[uid]
                        source_info_by_user[uid][f"{fb_name}_fallback"] = SourceExecutionInfo(
                            source=fb_name,
                            status="failed",
                            num_candidates=0,
                            latency_ms=fb_per_user_ms,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        src_ms = sum(info.latency_ms for info in source_info_by_user[uid].values())
                        results[uid] = CandidateGenerationResult(
                            user_id=uid,
                            candidates=merged[: cfg.max_candidates],
                            source_info=source_info_by_user[uid],
                            used_fallback=False,
                            fallback_source=None,
                            total_raw_candidates=total_raw,
                            total_unique_candidates=len({c.item_id for c in merged}),
                            total_latency_ms=src_ms,
                        )
            else:
                for uid in fallback_users:
                    merged, total_raw = preliminary[uid]
                    src_ms = sum(info.latency_ms for info in source_info_by_user[uid].values())
                    results[uid] = CandidateGenerationResult(
                        user_id=uid,
                        candidates=merged[: cfg.max_candidates],
                        source_info=source_info_by_user[uid],
                        used_fallback=False,
                        fallback_source=None,
                        total_raw_candidates=total_raw,
                        total_unique_candidates=len({c.item_id for c in merged}),
                        total_latency_ms=src_ms,
                    )

        return {uid: results[uid] for uid in ordered_users}


def _merge_fallback_candidates(
    *,
    fb_name: str,
    fb_cands: Sequence[SourceCandidate],
    existing_merged: Sequence[MergedCandidate],
    seen_items: set[int],
    cfg: CandidatePoolConfig,
    weight: float,
    item_metadata: Mapping[int, Mapping[str, Any]] | None,
) -> list[MergedCandidate]:
    """Merge unseen fallback candidates below any already-ranked candidates."""
    existing_ids = {c.item_id for c in existing_merged}
    needed = cfg.max_candidates - len(existing_merged)
    if needed <= 0:
        return []

    fb_filtered = [c for c in fb_cands if c.item_id not in existing_ids][:needed]
    if not fb_filtered:
        return []

    fb_merged = merge_candidates(
        {fb_name: fb_filtered},
        max_candidates=needed,
        fusion_strategy=cfg.fusion_strategy,
        source_weights={fb_name: weight},
        rrf_k=cfg.rrf_k,
        seen_items=seen_items | existing_ids,
        exclude_seen=cfg.exclude_seen,
        allowed_items=cfg.available_items,
        deduplicate=cfg.deduplicate,
        item_metadata=item_metadata,
    )
    if existing_merged and fb_merged:
        min_existing = min(c.score for c in existing_merged)
        max_fb = max(c.score for c in fb_merged)
        offset = (max_fb - min_existing + 1e-6) if max_fb >= min_existing else 0.0
        for cand in fb_merged:
            cand.score = cand.score - offset
            cand.metadata["is_fallback"] = True
    else:
        for cand in fb_merged:
            cand.metadata["is_fallback"] = True
    return fb_merged
