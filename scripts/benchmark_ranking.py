from __future__ import annotations

import statistics
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import polars as pl

from scripts.generate_candidates import (
    DEFAULT_ITEMS_PATH,
    build_default_orchestrator,
    load_train_rows,
)
from src.candidate_generation import CandidatePoolConfig, SourceConfig
from src.features.categories import load_item_categories
from src.ranking import (
    BaseRanker,
    HistoricalStatisticsStore,
    RankedRecommendationEngine,
    RankingFeatureExtractor,
    load_static_item_metadata,
)

MODELS_DIR = Path("data/models")
REPORTS_DIR = Path("reports/phase-6")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def run_benchmark(n_warm: int = 200, n_cold: int = 50, pool_k: int = 200) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_train_rows()
    item_categories = load_item_categories(DEFAULT_ITEMS_PATH)
    item_static_meta = load_static_item_metadata(DEFAULT_ITEMS_PATH)

    val_uids_set = set(
        pl.read_parquet(VALIDATION_PATH).select(["user_id"])["user_id"].to_list()
    )
    train_by_user: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in train_rows:
        uid = int(row["user_id"])
        if uid in val_uids_set:
            train_by_user[uid].append(row)

    warm_uids = sorted(train_by_user)[:n_warm]
    cold_uids = sorted(val_uids_set - set(train_by_user))[:n_cold]
    sample_histories: dict[int, list[dict[str, object]]] = {
        uid: train_by_user[uid] for uid in warm_uids
    }
    for uid in cold_uids:
        sample_histories[uid] = []

    pool_cfg = CandidatePoolConfig(
        sources={
            "popularity": SourceConfig(enabled=True, top_n=pool_k, weight=1.2),
            "content_based": SourceConfig(enabled=True, top_n=pool_k, weight=1.5),
            "item_item_cf": SourceConfig(enabled=True, top_n=pool_k, weight=0.7),
            "implicit_als": SourceConfig(enabled=True, top_n=pool_k, weight=0.8),
        },
        max_candidates=pool_k,
        fusion_strategy="rrf",
    )
    orchestrator = build_default_orchestrator(train_rows=train_rows, config=pool_cfg)
    stats_store = HistoricalStatisticsStore.from_interactions(
        train_rows,
        item_categories=item_categories,
        track_user_ids=set(warm_uids),
    )
    del train_rows

    cb_rec = orchestrator.generators["content_based"].recommender  # type: ignore[attr-defined]
    als_rec = orchestrator.generators["implicit_als"].recommender  # type: ignore[attr-defined]
    extractor = RankingFeatureExtractor(
        stats_store=stats_store,
        item_metadata=item_static_meta,
        content_recommender=cb_rec,
        als_recommender=als_rec,
    )

    ranker = BaseRanker.load(MODELS_DIR / "best_ranker")
    engine = RankedRecommendationEngine(
        orchestrator=orchestrator,
        feature_extractor=extractor,
        ranker=ranker,
    )

    # 1. Single-user end-to-end sequential latency (uninstrumented)
    single_uids = warm_uids[:40] + cold_uids[:10]
    cg_ms, feat_ms, rank_ms, tot_ms = [], [], [], []
    for uid in single_uids:
        res = engine.recommend(user_id=uid, k=10, history=sample_histories[uid])
        cg_ms.append(res.candidate_generation_ms)
        feat_ms.append(res.feature_extraction_ms)
        rank_ms.append(res.ranking_ms)
        tot_ms.append(res.total_ms)

    # 2. Batch inference latency (250 users, uninstrumented)
    t_b0 = time.perf_counter()
    batch_res = engine.recommend_batch(sample_histories, k=10)
    batch_s = time.perf_counter() - t_b0

    # 3. Traced Python peak memory pass on 64-user batch
    tracemalloc.start()
    _ = engine.recommend_batch({uid: sample_histories[uid] for uid in warm_uids[:64]}, k=10)
    _, batch_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        return s[min(int(0.95 * (len(s) - 1)), len(s) - 1)]

    rows = [
        {
            "mode": "single_user_sequential",
            "stage": "candidate_generation",
            "n_users": len(single_uids),
            "mean_ms": statistics.mean(cg_ms),
            "p50_ms": statistics.median(cg_ms),
            "p95_ms": _p95(cg_ms),
            "throughput_users_per_sec": 1000.0 / statistics.mean(cg_ms),
            "peak_traced_mb": 0.0,
            "artifact_size_mb": 0.0,
        },
        {
            "mode": "single_user_sequential",
            "stage": "feature_extraction",
            "n_users": len(single_uids),
            "mean_ms": statistics.mean(feat_ms),
            "p50_ms": statistics.median(feat_ms),
            "p95_ms": _p95(feat_ms),
            "throughput_users_per_sec": 1000.0 / statistics.mean(feat_ms),
            "peak_traced_mb": 0.0,
            "artifact_size_mb": 0.0,
        },
        {
            "mode": "single_user_sequential",
            "stage": "ranker_predict",
            "n_users": len(single_uids),
            "mean_ms": statistics.mean(rank_ms),
            "p50_ms": statistics.median(rank_ms),
            "p95_ms": _p95(rank_ms),
            "throughput_users_per_sec": 1000.0 / max(statistics.mean(rank_ms), 1e-6),
            "peak_traced_mb": 0.0,
            "artifact_size_mb": _dir_size_mb(MODELS_DIR / "best_ranker"),
        },
        {
            "mode": "single_user_sequential",
            "stage": "end_to_end_total",
            "n_users": len(single_uids),
            "mean_ms": statistics.mean(tot_ms),
            "p50_ms": statistics.median(tot_ms),
            "p95_ms": _p95(tot_ms),
            "throughput_users_per_sec": 1000.0 / statistics.mean(tot_ms),
            "peak_traced_mb": 0.0,
            "artifact_size_mb": _dir_size_mb(MODELS_DIR / "best_ranker"),
        },
        {
            "mode": "batch_end_to_end",
            "stage": "end_to_end_total",
            "n_users": len(batch_res),
            "mean_ms": (batch_s * 1000.0) / len(batch_res),
            "p50_ms": (batch_s * 1000.0) / len(batch_res),
            "p95_ms": (batch_s * 1000.0) / len(batch_res),
            "throughput_users_per_sec": len(batch_res) / batch_s,
            "peak_traced_mb": batch_peak_bytes / (1024 * 1024),
            "artifact_size_mb": _dir_size_mb(MODELS_DIR / "best_ranker"),
        },
    ]
    out_path = REPORTS_DIR / "performance_benchmark.csv"
    pl.DataFrame(rows).write_csv(out_path)
    print(
        f"Phase 6 benchmark saved to {out_path} | Batch={len(batch_res)/batch_s:.1f} users/s "
        f"| Single feat={statistics.mean(feat_ms):.2f}ms, rank={statistics.mean(rank_ms):.2f}ms",
        flush=True,
    )


if __name__ == "__main__":
    run_benchmark()
