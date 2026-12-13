from __future__ import annotations

import statistics
import time
import tracemalloc
from pathlib import Path

import polars as pl

from scripts.evaluate_candidate_generation import (
    VALIDATION_PATH,
    build_user_splits,
    load_validation_rows,
)
from scripts.generate_candidates import (
    build_default_orchestrator,
    load_train_rows,
)
from src.candidate_generation import CandidatePoolConfig, SourceConfig

REPORTS_DIR = Path("reports/phase-5")


def run_benchmark(n_warm: int = 200, n_cold: int = 50, pool_k: int = 200) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    t_load0 = time.perf_counter()
    train_rows = load_train_rows()
    val_rows = load_validation_rows(VALIDATION_PATH)
    warm_histories, _, _, cold_gt = build_user_splits(train_rows, val_rows)

    cfg = CandidatePoolConfig(
        sources={
            "popularity": SourceConfig(enabled=True, top_n=pool_k, weight=1.0),
            "content_based": SourceConfig(enabled=True, top_n=pool_k, weight=1.0),
            "item_item_cf": SourceConfig(enabled=True, top_n=pool_k, weight=1.0),
            "implicit_als": SourceConfig(enabled=True, top_n=pool_k, weight=1.0),
        },
        max_candidates=pool_k,
        fusion_strategy="rrf",
    )
    orchestrator = build_default_orchestrator(train_rows=train_rows, config=cfg)
    load_seconds = time.perf_counter() - t_load0

    # Measure static resident factor/embedding/sparse matrix memory in MB
    cb_rec = orchestrator.generators["content_based"].recommender  # type: ignore[attr-defined]
    iicf_rec = orchestrator.generators["item_item_cf"].recommender  # type: ignore[attr-defined]
    als_rec = orchestrator.generators["implicit_als"].recommender  # type: ignore[attr-defined]
    static_artifact_bytes = (
        int(cb_rec.embeddings.nbytes)
        + int(cb_rec.item_ids.nbytes)
        + int(iicf_rec.similarity_matrix.data.nbytes)
        + int(iicf_rec.similarity_matrix.indices.nbytes)
        + int(iicf_rec.similarity_matrix.indptr.nbytes)
        + int(als_rec.user_factors.nbytes)
        + int(als_rec.item_factors.nbytes)
    )

    # Deterministic sample: sorted user IDs across cold and warm users
    warm_sample_uids = sorted(warm_histories)[:n_warm]
    cold_sample_uids = sorted(cold_gt)[:n_cold]
    sample_histories: dict[int, list[dict[str, object]]] = {
        uid: warm_histories[uid] for uid in warm_sample_uids
    }
    for uid in cold_sample_uids:
        sample_histories[uid] = []

    # 1. Single-user sequential latency (uninstrumented for true runtime)
    single_uids = warm_sample_uids[:40] + cold_sample_uids[:10]
    single_latencies_ms: list[float] = []
    source_latencies_ms: dict[str, list[float]] = {
        src: [] for src in orchestrator.generators
    }

    for uid in single_uids:
        res = orchestrator.generate_for_user(
            user_id=uid,
            history=sample_histories[uid],
        )
        single_latencies_ms.append(res.total_latency_ms)
        for src, info in res.source_info.items():
            if src in source_latencies_ms and info.status in {"ok", "empty"}:
                source_latencies_ms[src].append(info.latency_ms)

    # 2. Batch latency & throughput across all n_warm + n_cold users (uninstrumented)
    t_batch0 = time.perf_counter()
    batch_results = orchestrator.generate_batch(sample_histories)
    batch_seconds = time.perf_counter() - t_batch0

    # 3. Separate lightweight tracemalloc pass on a small representative slice for peak allocation
    tracemalloc.start()
    _ = orchestrator.generate_for_user(
        user_id=warm_sample_uids[0],
        history=sample_histories[warm_sample_uids[0]],
    )
    _, single_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    batch_slice = {uid: sample_histories[uid] for uid in warm_sample_uids[:64]}
    _ = orchestrator.generate_batch(batch_slice)
    _, batch_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_batch_users = len(batch_results)
    throughput_ups = total_batch_users / batch_seconds if batch_seconds > 0 else 0.0
    sorted_single = sorted(single_latencies_ms)
    p50_ms = statistics.median(sorted_single)
    p95_idx = min(int(0.95 * (len(sorted_single) - 1)), len(sorted_single) - 1)
    p95_ms = sorted_single[p95_idx]

    rows: list[dict[str, object]] = [
        {
            "benchmark_mode": "startup_load",
            "scope": "all_models_and_data",
            "n_users": 0,
            "total_seconds": load_seconds,
            "mean_ms_per_user": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "throughput_users_per_sec": 0.0,
            "traced_current_mb": static_artifact_bytes / (1024 * 1024),
            "traced_peak_mb": static_artifact_bytes / (1024 * 1024),
        },
        {
            "benchmark_mode": "single_user_sequential",
            "scope": "orchestrator_total",
            "n_users": len(single_uids),
            "total_seconds": sum(single_latencies_ms) / 1000.0,
            "mean_ms_per_user": statistics.mean(single_latencies_ms),
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "throughput_users_per_sec": (
                1000.0 / statistics.mean(single_latencies_ms)
                if single_latencies_ms
                else 0.0
            ),
            "traced_current_mb": 0.0,
            "traced_peak_mb": single_peak_bytes / (1024 * 1024),
        },
        {
            "benchmark_mode": "batch_orchestration",
            "scope": "orchestrator_total",
            "n_users": total_batch_users,
            "total_seconds": batch_seconds,
            "mean_ms_per_user": (batch_seconds * 1000.0) / total_batch_users,
            "p50_ms": (batch_seconds * 1000.0) / total_batch_users,
            "p95_ms": (batch_seconds * 1000.0) / total_batch_users,
            "throughput_users_per_sec": throughput_ups,
            "traced_current_mb": 0.0,
            "traced_peak_mb": batch_peak_bytes / (1024 * 1024),
        },
    ]

    for src, lats in source_latencies_ms.items():
        if not lats:
            continue
        s_lats = sorted(lats)
        rows.append(
            {
                "benchmark_mode": "single_user_per_source",
                "scope": src,
                "n_users": len(s_lats),
                "total_seconds": sum(s_lats) / 1000.0,
                "mean_ms_per_user": statistics.mean(s_lats),
                "p50_ms": statistics.median(s_lats),
                "p95_ms": s_lats[min(int(0.95 * (len(s_lats) - 1)), len(s_lats) - 1)],
                "throughput_users_per_sec": (
                    1000.0 / statistics.mean(s_lats) if statistics.mean(s_lats) > 0 else 0.0
                ),
                "traced_current_mb": 0.0,
                "traced_peak_mb": 0.0,
            }
        )

    out_path = REPORTS_DIR / "performance_benchmark.csv"
    pl.DataFrame(rows).write_csv(out_path)
    print(f"Benchmark saved to {out_path}")
    print(
        f"Single-user mean={statistics.mean(single_latencies_ms):.2f}ms (P95={p95_ms:.2f}ms) | "
        f"Batch mean={(batch_seconds * 1000.0) / total_batch_users:.2f}ms ({throughput_ups:.1f} users/s)"
    )


if __name__ == "__main__":
    run_benchmark()
