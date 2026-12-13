from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    PopularityCandidateGenerator,
    SourceConfig,
)
from src.ranking import (
    BaseRanker,
    HistGBDTRanker,
    HistGBDTRankerConfig,
    HistoricalStatisticsStore,
    Phase5FusionRanker,
    RankedRecommendationEngine,
    RankingDatasetConfig,
    RankingFeatureExtractor,
    build_ranking_dataset,
    evaluate_ranker,
)
from src.recommenders.popularity import PopularityRecommender

REF_TS = datetime(2026, 1, 10, tzinfo=UTC)


def _row(uid: int, iid: int, *, rating: float = 5.0, days_ago: int = 1) -> dict[str, object]:
    return {
        "user_id": uid,
        "item_id": iid,
        "event_type": "review",
        "rating": rating,
        "event_ts": REF_TS - timedelta(days=days_ago),
    }


class _BrokenRanker(BaseRanker):
    def __init__(self) -> None:
        super().__init__(name="broken")

    def fit(self, train_dataset, val_dataset=None):
        return self

    def predict(self, X: np.ndarray, groups=None) -> np.ndarray:
        raise RuntimeError("boom")


def test_end_to_end_phase5_to_phase6_inference_and_fallbacks(tmp_path: Path) -> None:
    train_rows = [
        _row(1, 101, rating=5.0, days_ago=3),
        _row(2, 101, rating=5.0, days_ago=4),
        _row(2, 102, rating=5.0, days_ago=2),
        _row(3, 103, rating=5.0, days_ago=1),
        _row(4, 104, rating=5.0, days_ago=1),
    ]
    emb_path = tmp_path / "emb.parquet"
    pl.DataFrame(
        {
            "item_id": [101, 102, 103, 104],
            "embedding_0": [1.0, 0.95, 0.1, 0.0],
            "embedding_1": [0.0, 0.3122499, 0.9949874, 1.0],
        }
    ).write_parquet(emb_path)

    pop_rec = PopularityRecommender().fit(train_rows)
    pop_gen = PopularityCandidateGenerator(pop_rec)
    cb_gen = ContentBasedCandidateGenerator.from_embeddings(emb_path)

    orchestrator = CandidateGenerationOrchestrator(
        generators={"popularity": pop_gen, "content_based": cb_gen},
        config=CandidatePoolConfig(
            sources={
                "popularity": SourceConfig(enabled=True, top_n=4),
                "content_based": SourceConfig(enabled=True, top_n=4),
            },
            max_candidates=4,
            fusion_strategy="rrf",
        ),
        fallback_generator=pop_gen,
    )

    stats = HistoricalStatisticsStore.from_interactions(train_rows)
    extractor = RankingFeatureExtractor(
        stats_store=stats,
        content_recommender=cb_gen.recommender,
    )

    # Build tiny synthetic ranking dataset & evaluate two rankers on identical pools
    warm_histories = {1: [_row(1, 101)], 2: [_row(2, 101), _row(2, 102)]}
    target = {1: [_row(1, 102)], 2: [_row(2, 103)]}
    pools = {
        uid: orchestrator.generate_for_user(uid, history=hist).candidates
        for uid, hist in warm_histories.items()
    }
    ds = build_ranking_dataset(
        candidates_by_user=pools,
        target_rows_by_user=target,
        feature_extractor=extractor,
        histories_by_user=warm_histories,
        config=RankingDatasetConfig(max_negatives_per_group=5),
        is_training=True,
    )

    ranker = HistGBDTRanker(
        HistGBDTRankerConfig(max_iter=10, min_samples_leaf=1, early_stopping=False)
    ).fit(ds)

    eval_metrics = evaluate_ranker(
        ranker,
        ds,
        held_out_items={1: {102}, 2: {103}},
        total_catalog_items=4,
    )
    assert eval_metrics["users_evaluated"] == 2
    assert eval_metrics["ndcg_at_10"] > 0.0

    # End-to-end single-user and batch inference parity
    engine = RankedRecommendationEngine(
        orchestrator=orchestrator,
        feature_extractor=extractor,
        ranker=ranker,
    )
    single_res = engine.recommend(
        user_id=1, k=2, history=warm_histories[1], include_diagnostics=True
    )
    batch_res = engine.recommend_batch(
        {1: warm_histories[1], 99999: []},
        k=2,
        include_diagnostics=True,
    )
    assert [r.item_id for r in single_res.recommendations] == [
        r.item_id for r in batch_res[1].recommendations
    ]
    assert len(single_res.recommendations) == 2
    assert single_res.recommendations[0].rank == 1
    assert single_res.recommendations[0].diagnostics is not None

    # Cold-start unknown user triggers zero_history_cold_start fallback preserving Phase 5 pop
    assert batch_res[99999].used_fallback is True
    assert batch_res[99999].fallback_reason == "zero_history_cold_start"
    assert len(batch_res[99999].recommendations) == 2

    # Failing ranker degrades safely to Phase 5 fusion scores
    broken_engine = RankedRecommendationEngine(
        orchestrator=orchestrator,
        feature_extractor=extractor,
        ranker=_BrokenRanker(),
    )
    safe_res = broken_engine.recommend(user_id=1, k=2, history=warm_histories[1])
    assert safe_res.used_fallback is True
    assert safe_res.fallback_reason == "ranker_error:RuntimeError"
    assert len(safe_res.recommendations) == 2

    # Fusion baseline compatibility
    fusion_res = evaluate_ranker(Phase5FusionRanker(), ds, held_out_items={1: {102}, 2: {103}})
    assert fusion_res["users_evaluated"] == 2
