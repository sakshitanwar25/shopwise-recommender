"""Reproducible multi-concurrency HTTP load test for the ShopWise API (Workstream H)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import psutil

from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.services.model_service import ModelService


def _load_warm_and_product_ids(
    model_service: ModelService,
    val_path: Path,
    *,
    limit: int = 200,
) -> tuple[list[int], int]:
    assert model_service.history_store is not None
    assert model_service.catalog is not None

    train_user_set = set(np.unique(model_service.history_store._user_ids).tolist())
    warm_users: list[int] = []
    if val_path.exists():
        val_df = pl.read_parquet(val_path, columns=["user_id"]).unique()
        for uid in val_df["user_id"].to_list():
            if int(uid) in train_user_set:
                warm_users.append(int(uid))
                if len(warm_users) >= limit:
                    break
    if len(warm_users) < limit:
        for uid in train_user_set:
            if uid not in warm_users:
                warm_users.append(int(uid))
                if len(warm_users) >= limit:
                    break

    sample_pid = next(iter(model_service.catalog._items.keys()))
    if model_service.item_item_cf_recommender is not None:
        cf_data = model_service.item_item_cf_recommender.interaction_data
        if cf_data is not None and len(cf_data.item_ids) > 0:
            for cid in cf_data.item_ids[:200]:
                if model_service.catalog.get(int(cid)) is not None:
                    sample_pid = int(cid)
                    break

    return warm_users, sample_pid


async def _run_scenario(
    client: httpx.AsyncClient,
    *,
    scenario_name: str,
    concurrency: int,
    total_requests: int,
    make_request: Any,
    rss_proc: psutil.Process,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    semaphore = asyncio.Semaphore(concurrency)

    cpu_before = rss_proc.cpu_times()
    t_wall0 = time.perf_counter()

    async def _worker(idx: int) -> None:
        nonlocal errors
        async with semaphore:
            method, url, json_body = make_request(idx)
            t0 = time.perf_counter()
            try:
                resp = await client.request(method, url, json=json_body)
                if resp.status_code >= 400:
                    errors += 1
            except (httpx.HTTPError, TimeoutError, RuntimeError):
                errors += 1
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.gather(*(_worker(i) for i in range(total_requests)))
    wall_s = max(1e-6, time.perf_counter() - t_wall0)
    cpu_after = rss_proc.cpu_times()
    cpu_util_pct = (
        ((cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)) / wall_s
    ) * 100.0
    rss_mb = float(rss_proc.memory_info().rss) / (1024.0 * 1024.0)

    return {
        "scenario": scenario_name,
        "concurrency": concurrency,
        "requests": total_requests,
        "errors": errors,
        "error_rate_pct": (100.0 * errors / max(1, total_requests)),
        "rps": total_requests / wall_s,
        "mean_ms": float(np.mean(latencies_ms)),
        "p50_ms": float(np.percentile(latencies_ms, 50.0)),
        "p95_ms": float(np.percentile(latencies_ms, 95.0)),
        "p99_ms": float(np.percentile(latencies_ms, 99.0)),
        "cpu_pct": cpu_util_pct,
        "rss_mb": rss_mb,
    }


async def run_load_tests(
    *,
    concurrencies: list[int],
    requests_per_level: int = 80,
    enable_cache: bool = False,
    output_dir: Path = Path("reports/phase-8"),
) -> list[dict[str, Any]]:
    proc = psutil.Process(os.getpid())
    settings = ApiSettings(load_models_on_startup=False, cache_enabled=enable_cache)
    model_service = ModelService(settings)
    model_service.load_models()
    assert model_service.is_ready, model_service.initialization_error

    warm_users, sample_pid = _load_warm_and_product_ids(
        model_service,
        Path("data/processed/validation_interactions.parquet"),
        limit=max(200, requests_per_level),
    )

    app = create_app(settings, model_service=model_service)
    results: list[dict[str, Any]] = []

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Warm-up 2 requests
        await client.get("/health")
        await client.get(f"/recommendations/{warm_users[0]}?k=10")

        for c in concurrencies:
            results.append(
                await _run_scenario(
                    client,
                    scenario_name="GET /health",
                    concurrency=c,
                    total_requests=requests_per_level,
                    make_request=lambda _i: ("GET", "/health", None),
                    rss_proc=proc,
                )
            )
            results.append(
                await _run_scenario(
                    client,
                    scenario_name="GET /recommendations/{user_id} (uncached)",
                    concurrency=c,
                    total_requests=requests_per_level,
                    make_request=lambda i: (
                        "GET",
                        f"/recommendations/{warm_users[i % len(warm_users)]}?k=10",
                        None,
                    ),
                    rss_proc=proc,
                )
            )
            results.append(
                await _run_scenario(
                    client,
                    scenario_name="GET /products/{id}/similar?method=content",
                    concurrency=c,
                    total_requests=requests_per_level,
                    make_request=lambda _i: (
                        "GET",
                        f"/products/{sample_pid}/similar?k=10&method=content",
                        None,
                    ),
                    rss_proc=proc,
                )
            )
            results.append(
                await _run_scenario(
                    client,
                    scenario_name="POST /recommendations/batch (n=10)",
                    concurrency=c,
                    total_requests=max(10, requests_per_level // 4),
                    make_request=lambda i: (
                        "POST",
                        "/recommendations/batch",
                        {
                            "user_ids": [
                                warm_users[(i * 10 + j) % len(warm_users)]
                                for j in range(10)
                            ],
                            "k": 10,
                        },
                    ),
                    rss_proc=proc,
                )
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "load_test_results.csv"
    md_path = output_dir / "load_test_results.md"

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    **r,
                    "error_rate_pct": f"{r['error_rate_pct']:.2f}",
                    "rps": f"{r['rps']:.2f}",
                    "mean_ms": f"{r['mean_ms']:.2f}",
                    "p50_ms": f"{r['p50_ms']:.2f}",
                    "p95_ms": f"{r['p95_ms']:.2f}",
                    "p99_ms": f"{r['p99_ms']:.2f}",
                    "cpu_pct": f"{r['cpu_pct']:.1f}",
                    "rss_mb": f"{r['rss_mb']:.1f}",
                }
            )

    md_lines = [
        "# ShopWise API Multi-Concurrency Load Test Results",
        "",
        f"- **Cache Enabled:** `{enable_cache}` | **Requests/Level:** `{requests_per_level}`",
        "",
        "| Scenario | Concurrency | Requests | Errors | Error % | RPS | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | CPU % | RSS (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['scenario']}` | {r['concurrency']} | {r['requests']} | {r['errors']} | "
            f"{r['error_rate_pct']:.2f}% | {r['rps']:.2f} | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['cpu_pct']:.1f}% | {r['rss_mb']:.1f} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ShopWise API load tests.")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--enable-cache", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/phase-8"))
    args = parser.parse_args()
    asyncio.run(
        run_load_tests(
            concurrencies=args.concurrencies,
            requests_per_level=args.requests,
            enable_cache=args.enable_cache,
            output_dir=args.output_dir,
        )
    )


if __name__ == "__main__":
    main()
