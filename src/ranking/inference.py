from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.candidate_generation.base import (
    extract_seen_items,
    validate_k,
    validate_user_id,
)
from src.candidate_generation.candidate_orchestrator import (
    CandidateGenerationOrchestrator,
)
from src.candidate_generation.config import CandidatePoolConfig
from src.candidate_generation.schemas import CandidateGenerationResult, MergedCandidate
from src.observability.tracing import get_active_tracing
from src.ranking.feature_extractor import RankingFeatureExtractor
from src.ranking.feature_schema import FEATURE_NAMES
from src.ranking.ranker import BaseRanker, Phase5FusionRanker

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RankedRecommendation:
    """Final ranked recommendation returned by the Phase 6 ranking engine."""

    user_id: int
    item_id: int
    score: float
    rank: int
    sources: list[str]
    source_scores: dict[str, float]
    source_ranks: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, float] | None = None


@dataclass
class RankedRecommendationResult:
    """End-to-end recommendation payload combining Phase 5 & Phase 6 telemetry."""

    user_id: int
    recommendations: list[RankedRecommendation]
    candidate_pool_size: int
    used_fallback: bool
    fallback_reason: str | None
    candidate_generation_ms: float
    feature_extraction_ms: float
    ranking_ms: float
    total_ms: float


class RankedRecommendationEngine:
    """Two-stage recommender connecting Phase 5 Candidate Generation + Phase 6 LTR."""

    def __init__(
        self,
        *,
        orchestrator: CandidateGenerationOrchestrator,
        feature_extractor: RankingFeatureExtractor,
        ranker: BaseRanker | None = None,
        cold_start_policy: str = "preserve_phase5",
    ) -> None:
        if cold_start_policy not in {"preserve_phase5", "apply_ranker"}:
            raise ValueError(
                "cold_start_policy must be 'preserve_phase5' or 'apply_ranker'"
            )
        self.orchestrator = orchestrator
        self.feature_extractor = feature_extractor
        self.ranker: BaseRanker = ranker if ranker is not None else Phase5FusionRanker()
        self.cold_start_policy = cold_start_policy
        self._fusion_fallback = Phase5FusionRanker()

    def _should_fallback_to_fusion(
        self,
        user_id: int,
        history: Sequence[object] | None,
        pool_result: CandidateGenerationResult,
    ) -> str | None:
        if pool_result.used_fallback:
            return "candidate_pool_fallback"
        if self.cold_start_policy == "preserve_phase5":
            seen = extract_seen_items(history)
            has_stored = int(user_id) in self.feature_extractor.stats_store.user_stats
            if not seen and not has_stored:
                return "zero_history_cold_start"
        return None

    def rank_candidate_pool(
        self,
        *,
        user_id: int,
        pool_result: CandidateGenerationResult,
        k: int = 10,
        history: Sequence[object] | None = None,
        include_diagnostics: bool = False,
    ) -> RankedRecommendationResult:
        """Score and re-order a pre-retrieved Phase 5 CandidateGenerationResult."""
        uid = validate_user_id(user_id)
        limit = validate_k(k)
        candidates = pool_result.candidates

        if not candidates:
            return RankedRecommendationResult(
                user_id=uid,
                recommendations=[],
                candidate_pool_size=0,
                used_fallback=True,
                fallback_reason="empty_candidate_pool",
                candidate_generation_ms=pool_result.total_latency_ms,
                feature_extraction_ms=0.0,
                ranking_ms=0.0,
                total_ms=pool_result.total_latency_ms,
            )

        t_feat0 = time.perf_counter()
        X = self.feature_extractor.extract_for_user(
            user_id=uid,
            candidates=candidates,
            history=history,
        )
        feat_ms = (time.perf_counter() - t_feat0) * 1000.0

        fallback_reason = self._should_fallback_to_fusion(uid, history, pool_result)
        used_fallback = fallback_reason is not None

        t_rank0 = time.perf_counter()
        if fallback_reason is not None:
            scores = np.array([float(c.score) for c in candidates], dtype=np.float32)
        else:
            try:
                scores = self.ranker.predict(
                    X,
                    groups=np.array([len(candidates)], dtype=np.int32),
                )
                if scores.shape[0] != len(candidates) or not np.any(np.isfinite(scores)):
                    raise ValueError("Ranker returned invalid or non-finite scores")
            except (RuntimeError, ValueError, TypeError, FloatingPointError) as exc:
                logger.warning(
                    "Ranker '%s' failed for user %s, falling back to Phase 5 fusion: %s",
                    self.ranker.name,
                    uid,
                    exc,
                )
                scores = self._fusion_fallback.predict(X)
                used_fallback = True
                fallback_reason = f"ranker_error:{type(exc).__name__}"
        rank_ms = (time.perf_counter() - t_rank0) * 1000.0

        clean_scores = np.nan_to_num(
            scores.astype(np.float64, copy=False),
            nan=-1e12,
            posinf=1e12,
            neginf=-1e12,
        )
        cand_ids = np.array([int(c.item_id) for c in candidates], dtype=np.int64)
        order = np.lexsort((cand_ids, -clean_scores))

        recs: list[RankedRecommendation] = []
        for rank_idx, pos in enumerate(order[:limit], start=1):
            cand: MergedCandidate = candidates[int(pos)]
            diag = (
                {
                    fname: float(X[int(pos), f_i])
                    for f_i, fname in enumerate(FEATURE_NAMES)
                }
                if include_diagnostics
                else None
            )
            recs.append(
                RankedRecommendation(
                    user_id=uid,
                    item_id=int(cand.item_id),
                    score=float(clean_scores[int(pos)]),
                    rank=rank_idx,
                    sources=list(cand.sources),
                    source_scores=dict(cand.source_scores),
                    source_ranks=dict(cand.source_ranks),
                    metadata=dict(cand.metadata),
                    diagnostics=diag,
                )
            )

        return RankedRecommendationResult(
            user_id=uid,
            recommendations=recs,
            candidate_pool_size=len(candidates),
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            candidate_generation_ms=pool_result.total_latency_ms,
            feature_extraction_ms=feat_ms,
            ranking_ms=rank_ms,
            total_ms=pool_result.total_latency_ms + feat_ms + rank_ms,
        )

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        pool_config_override: CandidatePoolConfig | None = None,
        include_diagnostics: bool = False,
    ) -> RankedRecommendationResult:
        """Execute end-to-end Phase 5 retrieval + Phase 6 LTR for one user."""
        uid = validate_user_id(user_id)
        limit = validate_k(k)
        tracing = get_active_tracing()
        use_trace = tracing is not None and tracing.enabled

        cg_ctx = (
            tracing.start_span(
                "recommendation.candidate_generation",
                attributes={"shopwise.pool_max_candidates": self.orchestrator.config.max_candidates},
            )
            if use_trace and tracing is not None
            else nullcontext()
        )
        with cg_ctx:
            pool_result = self.orchestrator.generate_for_user(
                user_id=uid,
                history=history,
                context=context,
                config_override=pool_config_override,
            )

        rank_ctx = (
            tracing.start_span(
                "recommendation.ranking",
                attributes={
                    "shopwise.candidate_pool_size": len(pool_result.candidates),
                    "shopwise.k": limit,
                },
            )
            if use_trace and tracing is not None
            else nullcontext()
        )
        with rank_ctx:
            return self.rank_candidate_pool(
                user_id=uid,
                pool_result=pool_result,
                k=limit,
                history=history,
                include_diagnostics=include_diagnostics,
            )

    def recommend_batch(
        self,
        user_histories: Mapping[int, Sequence[object]],
        k: int = 10,
        *,
        contexts: Mapping[int, Mapping[str, Any]] | None = None,
        pool_config_override: CandidatePoolConfig | None = None,
        include_diagnostics: bool = False,
    ) -> dict[int, RankedRecommendationResult]:
        """Execute batch Phase 5 retrieval followed by vectorized Phase 6 ranking."""
        limit = validate_k(k)
        if not user_histories:
            return {}

        ordered_uids = [validate_user_id(uid) for uid in user_histories]
        normalized_histories = {
            validate_user_id(uid): hist for uid, hist in user_histories.items()
        }
        pool_results = self.orchestrator.generate_batch(
            normalized_histories,
            contexts=contexts,
            config_override=pool_config_override,
        )

        # Extract features across all non-empty pools and score in one vectorized batch.
        results: dict[int, RankedRecommendationResult] = {}
        active_uids: list[int] = []
        active_feats: list[np.ndarray] = []
        active_groups: list[int] = []
        active_feat_ms: dict[int, float] = {}
        fallback_reasons: dict[int, str | None] = {}

        for uid in ordered_uids:
            pool_res = pool_results[uid]
            if not pool_res.candidates:
                results[uid] = self.rank_candidate_pool(
                    user_id=uid,
                    pool_result=pool_res,
                    k=limit,
                    history=normalized_histories[uid],
                    include_diagnostics=include_diagnostics,
                )
                continue

            fb_reason = self._should_fallback_to_fusion(
                uid, normalized_histories[uid], pool_res
            )
            fallback_reasons[uid] = fb_reason
            if fb_reason is not None:
                results[uid] = self.rank_candidate_pool(
                    user_id=uid,
                    pool_result=pool_res,
                    k=limit,
                    history=normalized_histories[uid],
                    include_diagnostics=include_diagnostics,
                )
                continue

            t_f0 = time.perf_counter()
            X_u = self.feature_extractor.extract_for_user(
                user_id=uid,
                candidates=pool_res.candidates,
                history=normalized_histories[uid],
            )
            active_feat_ms[uid] = (time.perf_counter() - t_f0) * 1000.0
            active_uids.append(uid)
            active_feats.append(X_u)
            active_groups.append(len(pool_res.candidates))

        if active_uids:
            X_all = np.vstack(active_feats).astype(np.float32, copy=False)
            groups_arr = np.asarray(active_groups, dtype=np.int32)
            t_r0 = time.perf_counter()
            try:
                all_scores = self.ranker.predict(X_all, groups=groups_arr)
                if all_scores.shape[0] != X_all.shape[0] or not np.any(
                    np.isfinite(all_scores)
                ):
                    raise ValueError("Batch ranker returned invalid scores")
                batch_fallback_err: str | None = None
            except (RuntimeError, ValueError, TypeError, FloatingPointError) as exc:
                logger.warning("Batch ranker failed, falling back to Phase 5: %s", exc)
                all_scores = self._fusion_fallback.predict(X_all)
                batch_fallback_err = f"ranker_error:{type(exc).__name__}"
            rank_ms_per_user = (time.perf_counter() - t_r0) * 1000.0 / len(active_uids)

            offset = 0
            for idx, uid in enumerate(active_uids):
                size = active_groups[idx]
                u_scores = np.nan_to_num(
                    all_scores[offset : offset + size].astype(np.float64, copy=False),
                    nan=-1e12,
                    posinf=1e12,
                    neginf=-1e12,
                )
                u_X = active_feats[idx]
                offset += size
                pool_res = pool_results[uid]
                cands = pool_res.candidates
                cand_ids = np.array([int(c.item_id) for c in cands], dtype=np.int64)
                order = np.lexsort((cand_ids, -u_scores))
                recs: list[RankedRecommendation] = []
                for rank_pos, pos in enumerate(order[:limit], start=1):
                    cand = cands[int(pos)]
                    diag = (
                        {
                            fname: float(u_X[int(pos), f_i])
                            for f_i, fname in enumerate(FEATURE_NAMES)
                        }
                        if include_diagnostics
                        else None
                    )
                    recs.append(
                        RankedRecommendation(
                            user_id=uid,
                            item_id=int(cand.item_id),
                            score=float(u_scores[int(pos)]),
                            rank=rank_pos,
                            sources=list(cand.sources),
                            source_scores=dict(cand.source_scores),
                            source_ranks=dict(cand.source_ranks),
                            metadata=dict(cand.metadata),
                            diagnostics=diag,
                        )
                    )
                f_ms = active_feat_ms[uid]
                results[uid] = RankedRecommendationResult(
                    user_id=uid,
                    recommendations=recs,
                    candidate_pool_size=len(cands),
                    used_fallback=batch_fallback_err is not None,
                    fallback_reason=batch_fallback_err,
                    candidate_generation_ms=pool_res.total_latency_ms,
                    feature_extraction_ms=f_ms,
                    ranking_ms=rank_ms_per_user,
                    total_ms=pool_res.total_latency_ms + f_ms + rank_ms_per_user,
                )

        return {uid: results[uid] for uid in ordered_uids}
