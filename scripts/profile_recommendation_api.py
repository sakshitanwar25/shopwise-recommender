"""Reproducible performance profiling script for the ShopWise Recommendation API.

Profiles:
1. ModelService startup & artifact loading stages + tracemalloc / psutil RSS.
2. Component-level execution stages (Popularity, ContentBased, ItemItemCF, ALS,
   Orchestrator, FeatureExtraction, Ranker, Full Engine single + batch=25).
3. cProfile top cumulative CPU hotspots on warm single-user recommendation.
4. End-to-end FastAPI HTTP endpoints via TestClient (P50 / P95 / P99 / Mean / RPS).
"""

from __future__ import annotations

import argparse
import cProfile
import csv
import io
import os
import pstats
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
from fastapi.testclient import TestClient

from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.services.model_service import ModelService
from src.api.services.recommendation_service import RecommendationService
from src.candidate_generation.config import CandidatePoolConfig


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _rss_mb(proc: psutil.Process) -> float:
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def _measure_fn(fn: Callable[[], Any], n_iters: int) -> dict[str, float]:
    times_ms: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = sum(times_ms) / 1000.0
    return {
        "samples": float(len(times_ms)),
        "mean_ms": float(np.mean(times_ms)) if times_ms else 0.0,
        "p50_ms": _pct(times_ms, 50.0),
        "p95_ms": _pct(times_ms, 95.0),
        "p99_ms": _pct(times_ms, 99.0),
        "rps": (len(times_ms) / total_s) if total_s > 0 else 0.0,
    }


def _sample_users(
    model_service: ModelService,
    val_path: Path,
    *,
    n_warm: int,
    seed: int = 42,
) -> tuple[list[int], list[int], int]:
    assert model_service.history_store is not None
    assert model_service.catalog is not None

    rng = np.random.default_rng(seed)
    train_user_set = set(np.unique(model_service.history_store._user_ids).tolist())
    val_users: list[int] = []
    if val_path.exists():
        val_df = pl.read_parquet(val_path, columns=["user_id"]).unique()
        val_users = [
            int(u)
            for u in val_df["user_id"].to_list()
            if int(u) in train_user_set
        ]
    if len(val_users) < n_warm:
        # Top up cleanly from stored training users if validation overlap is smaller.
        all_train = list(train_user_set)
        rng.shuffle(all_train)
        seen = set(val_users)
        for uid in all_train:
            if uid not in seen:
                val_users.append(int(uid))
                seen.add(uid)
            if len(val_users) >= n_warm * 2:
                break

    if len(val_users) > n_warm:
        idx = rng.choice(len(val_users), size=n_warm, replace=False)
        warm_sample = [int(val_users[int(i)]) for i in idx]
    else:
        warm_sample = [int(u) for u in val_users]

    cold_sample = [9_000_000_000_000 + i for i in range(max(10, n_warm // 3))]

    sample_pid = next(iter(model_service.catalog._items.keys()))
    if model_service.item_item_cf_recommender is not None:
        cf_items = model_service.item_item_cf_recommender.interaction_data
        if cf_items is not None and len(cf_items.item_ids) > 0:
            for candidate_pid in cf_items.item_ids[:500]:
                cid = int(candidate_pid)
                if model_service.catalog.get(cid) is not None:
                    sample_pid = cid
                    break

    return warm_sample, cold_sample, sample_pid


def run_profile(
    *,
    n_warm_requests: int = 60,
    n_batch_requests: int = 10,
    batch_size: int = 25,
    k: int = 10,
    enable_cache: bool = False,
    output_prefix: Path = Path("reports/phase-8/performance_baseline"),
) -> None:
    proc = psutil.Process(os.getpid())
    rss_start = _rss_mb(proc)

    settings = ApiSettings(load_models_on_startup=False, cache_enabled=enable_cache)
    model_service = ModelService(settings)

    t_load0 = time.perf_counter()
    model_service.load_models()
    startup_s = time.perf_counter() - t_load0
    rss_after_load = _rss_mb(proc)

    assert model_service.is_ready, f"ModelService not ready: {model_service.initialization_error}"
    assert model_service.engine is not None
    assert model_service.history_store is not None
    assert model_service.orchestrator is not None
    assert model_service.feature_extractor is not None

    warm_users, cold_users, sample_pid = _sample_users(
        model_service,
        Path("data/processed/validation_interactions.parquet"),
        n_warm=n_warm_requests,
    )

    rec_service = RecommendationService(model_service)

    # Warm-up one request before timing so lazy caches / JIT paths don't skew P50
    warmup_uid = warm_users[0]
    rec_service.recommend_for_user(user_id=warmup_uid, k=k)

    rows: list[dict[str, Any]] = [
        {
            "category": "startup",
            "benchmark": "model_service.load_models",
            "samples": 1,
            "mean_ms": startup_s * 1000.0,
            "p50_ms": startup_s * 1000.0,
            "p95_ms": startup_s * 1000.0,
            "p99_ms": startup_s * 1000.0,
            "rps": 0.0,
            "rss_mb": rss_after_load,
            "notes": f"rss_delta_mb={rss_after_load - rss_start:.1f}",
        }
    ]

    # Stage breakdown on warm users
    n_stage = min(30, len(warm_users))
    stage_users = warm_users[:n_stage]
    orch = model_service.orchestrator
    feat_ext = model_service.feature_extractor
    ranker = model_service.ranker
    assert ranker is not None

    stage_latencies: dict[str, list[float]] = {
        "history_lookup": [],
        "source_popularity": [],
        "source_content_based": [],
        "source_item_item_cf": [],
        "source_implicit_als": [],
        "orchestrator_generate": [],
        "feature_extraction": [],
        "ranker_predict": [],
        "engine_recommend_warm": [],
    }
    pool_cfg: CandidatePoolConfig = orch.config
    for uid in stage_users:
        t0 = time.perf_counter()
        hist = model_service.history_store.get_user_history(uid)
        stage_latencies["history_lookup"].append((time.perf_counter() - t0) * 1000.0)

        for src_name, gen in orch.generators.items():
            ts = time.perf_counter()
            gen.generate(uid, k=settings.default_pool_size, history=hist, exclude_seen=True)
            key = f"source_{src_name}"
            if key in stage_latencies:
                stage_latencies[key].append((time.perf_counter() - ts) * 1000.0)

        t_cg = time.perf_counter()
        pool = orch.generate_for_user(user_id=uid, history=hist, config_override=pool_cfg)
        stage_latencies["orchestrator_generate"].append((time.perf_counter() - t_cg) * 1000.0)

        t_fe = time.perf_counter()
        feat_mat = feat_ext.extract_for_user(
            user_id=uid,
            candidates=pool.candidates,
            history=hist,
        )
        stage_latencies["feature_extraction"].append((time.perf_counter() - t_fe) * 1000.0)

        t_rk = time.perf_counter()
        if feat_mat.shape[0] > 0:
            ranker.predict(
                feat_mat,
                groups=np.array([len(pool.candidates)], dtype=np.int32),
            )
        stage_latencies["ranker_predict"].append((time.perf_counter() - t_rk) * 1000.0)

        t_eng = time.perf_counter()
        model_service.engine.recommend(user_id=uid, k=k, history=hist)
        stage_latencies["engine_recommend_warm"].append((time.perf_counter() - t_eng) * 1000.0)

    for stage_name, vals in stage_latencies.items():
        total_s = sum(vals) / 1000.0
        rows.append(
            {
                "category": "stage",
                "benchmark": stage_name,
                "samples": len(vals),
                "mean_ms": float(np.mean(vals)),
                "p50_ms": _pct(vals, 50.0),
                "p95_ms": _pct(vals, 95.0),
                "p99_ms": _pct(vals, 99.0),
                "rps": (len(vals) / total_s) if total_s > 0 else 0.0,
                "rss_mb": _rss_mb(proc),
                "notes": "service_internal",
            }
        )

    # cProfile + tracemalloc snapshot on 10 warm single-user calls
    tracemalloc.start()
    profiler = cProfile.Profile()
    profiler.enable()
    for uid in stage_users[:10]:
        rec_service.recommend_for_user(user_id=uid, k=k)
    profiler.disable()
    current_mem_b, peak_mem_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    sio = io.StringIO()
    ps = pstats.Stats(profiler, stream=sio).sort_stats("cumtime")
    ps.print_stats(18)
    cprofile_text = sio.getvalue()

    # HTTP Endpoint Benchmarks via TestClient reusing already loaded model_service
    app = create_app(settings, model_service=model_service)
    http_rows: list[dict[str, Any]] = []
    with TestClient(app) as client:
        # Warm-up
        client.get("/health")
        client.get(f"/recommendations/{warmup_uid}?k={k}")

        health_stats = _measure_fn(lambda: client.get("/health"), 50)
        http_rows.append({"benchmark": "GET /health", **health_stats, "notes": ""})

        ready_stats = _measure_fn(lambda: client.get("/ready"), 30)
        http_rows.append({"benchmark": "GET /ready", **ready_stats, "notes": ""})

        warm_idx = 0

        def _get_warm() -> None:
            nonlocal warm_idx
            uid = warm_users[warm_idx % len(warm_users)]
            warm_idx += 1
            resp = client.get(f"/recommendations/{uid}?k={k}")
            assert resp.status_code == 200

        warm_stats = _measure_fn(_get_warm, n_warm_requests)
        http_rows.append({"benchmark": f"GET /recommendations/{{user_id}} (warm, k={k})", **warm_stats, "notes": f"n_users={len(warm_users)}"})

        cold_idx = 0

        def _get_cold() -> None:
            nonlocal cold_idx
            uid = cold_users[cold_idx % len(cold_users)]
            cold_idx += 1
            resp = client.get(f"/recommendations/{uid}?k={k}")
            assert resp.status_code == 200

        cold_stats = _measure_fn(_get_cold, max(15, n_warm_requests // 3))
        http_rows.append({"benchmark": f"GET /recommendations/{{user_id}} (cold, k={k})", **cold_stats, "notes": "cold_start"})

        post_idx = 0

        def _post_rec() -> None:
            nonlocal post_idx
            uid = warm_users[post_idx % len(warm_users)]
            post_idx += 1
            resp = client.post("/recommendations", json={"user_id": uid, "k": k})
            assert resp.status_code == 200

        post_stats = _measure_fn(_post_rec, min(30, n_warm_requests))
        http_rows.append({"benchmark": f"POST /recommendations (warm, k={k})", **post_stats, "notes": ""})

        batch_uids = warm_users[:batch_size]
        batch_stats = _measure_fn(
            lambda: client.post("/recommendations/batch", json={"user_ids": batch_uids, "k": k}),
            n_batch_requests,
        )
        http_rows.append(
            {
                "benchmark": f"POST /recommendations/batch (n={len(batch_uids)}, k={k})",
                **batch_stats,
                "notes": f"per_user_p50_ms={batch_stats['p50_ms'] / max(1, len(batch_uids)):.2f}",
            }
        )

        detail_stats = _measure_fn(lambda: client.get(f"/products/{sample_pid}"), 40)
        http_rows.append({"benchmark": "GET /products/{product_id}", **detail_stats, "notes": f"pid={sample_pid}"})

        sim_cf_stats = _measure_fn(lambda: client.get(f"/products/{sample_pid}/similar?k={k}&method=auto"), 30)
        http_rows.append({"benchmark": "GET /products/{product_id}/similar?method=auto", **sim_cf_stats, "notes": f"pid={sample_pid}"})

        sim_cb_stats = _measure_fn(lambda: client.get(f"/products/{sample_pid}/similar?k={k}&method=content"), 20)
        http_rows.append({"benchmark": "GET /products/{product_id}/similar?method=content", **sim_cb_stats, "notes": f"pid={sample_pid}"})

    rss_end = _rss_mb(proc)
    for hr in http_rows:
        rows.append(
            {
                "category": "http",
                "benchmark": hr["benchmark"],
                "samples": int(hr["samples"]),
                "mean_ms": hr["mean_ms"],
                "p50_ms": hr["p50_ms"],
                "p95_ms": hr["p95_ms"],
                "p99_ms": hr["p99_ms"],
                "rps": hr["rps"],
                "rss_mb": rss_end,
                "notes": hr["notes"],
            }
        )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    md_path = output_prefix.with_suffix(".md")

    fieldnames = ["category", "benchmark", "samples", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "rps", "rss_mb", "notes"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    **r,
                    "mean_ms": f"{r['mean_ms']:.3f}",
                    "p50_ms": f"{r['p50_ms']:.3f}",
                    "p95_ms": f"{r['p95_ms']:.3f}",
                    "p99_ms": f"{r['p99_ms']:.3f}",
                    "rps": f"{r['rps']:.2f}",
                    "rss_mb": f"{r['rss_mb']:.2f}",
                }
            )

    md_lines = [
        f"# ShopWise API Performance Profile ({output_prefix.name})",
        "",
        f"- **Startup Time:** `{startup_s:.2f} s`",
        f"- **RSS Memory:** Start `{rss_start:.1f} MB` -> After Load `{rss_after_load:.1f} MB` -> End `{rss_end:.1f} MB`",
        f"- **Tracemalloc Peak (10 Inference Requests):** `{peak_mem_b / (1024 * 1024):.2f} MB` (current `{current_mem_b / (1024 * 1024):.2f} MB`)",
        f"- **Samples:** Warm requests `{n_warm_requests}`, Stage samples `{n_stage}`, Batch `{n_batch_requests} x {batch_size}` users",
        "",
        "## Component & Endpoint Latencies",
        "",
        "| Category | Benchmark | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | RPS | RSS (MB) | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['category']} | `{r['benchmark']}` | {int(r['samples'])} | "
            f"{r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | "
            f"{r['rps']:.2f} | {r['rss_mb']:.1f} | {r['notes']} |"
        )
    md_lines.extend(
        [
            "",
            "## cProfile Top Cumulative Functions (10 Warm Requests)",
            "",
            "```text",
            cprofile_text.strip(),
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile ShopWise Recommendation API stages and endpoints.")
    parser.add_argument("--warm-requests", type=int, default=60)
    parser.add_argument("--batch-requests", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--enable-cache", action="store_true")
    parser.add_argument("--output-prefix", type=Path, default=Path("reports/phase-8/performance_baseline"))
    args = parser.parse_args()
    run_profile(
        n_warm_requests=args.warm_requests,
        n_batch_requests=args.batch_requests,
        batch_size=args.batch_size,
        k=args.k,
        enable_cache=args.enable_cache,
        output_prefix=args.output_prefix,
    )


if __name__ == "__main__":
    main()
