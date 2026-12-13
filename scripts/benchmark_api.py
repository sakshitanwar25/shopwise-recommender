from __future__ import annotations

import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.services.model_service import (
    CompactHistoryStore,
    ModelService,
    ProductCatalog,
)
from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidatePoolConfig,
)
from src.candidate_generation.base import CandidateGenerator
from src.candidate_generation.schemas import SourceCandidate
from src.ranking import (
    HistoricalStatisticsStore,
    Phase5FusionRanker,
    RankedRecommendationEngine,
    RankingFeatureExtractor,
)
from src.recommenders.content_based import ContentBasedRecommender

REPORTS_DIR = Path("reports/phase-7")


class _MockGen(CandidateGenerator):
    def __init__(self, name: str, items: list[int]) -> None:
        super().__init__(name=name)
        self._items = items

    def generate(
        self,
        user_id: int,
        k: int = 100,
        *,
        history=None,
        context=None,
        exclude_seen: bool = True,
        allowed_items=None,
    ) -> list[SourceCandidate]:
        del user_id, history, context, exclude_seen, allowed_items
        return [
            SourceCandidate(item_id=iid, score=float(k - idx), rank=idx + 1, source=self.name)
            for idx, iid in enumerate(self._items[:k])
        ]


def _build_mock_service(settings: ApiSettings) -> ModelService:
    svc = ModelService(settings)
    items = list(range(101, 141))
    svc.catalog = ProductCatalog(
        item_rows={
            iid: {
                "product_id": iid,
                "source_item_id": f"MOCK{iid}",
                "product_title": f"Mock Product {iid}",
                "inferred_category": "Skin Care",
                "main_category": "All Beauty",
                "price": 15.0,
                "average_rating": 4.5,
                "rating_number": 10,
                "product_description": None,
                "product_features": None,
                "product_details": None,
            }
            for iid in items
        },
        categories={iid: "Skin Care" for iid in items},
        titles={iid: f"Mock Product {iid}" for iid in items},
        category_items={"Skin Care": set(items)},
        static_meta={},
    )
    svc.history_store = CompactHistoryStore(
        user_ids=np.array([], dtype=np.int64),
        item_ids=np.array([], dtype=np.int64),
        ratings=np.array([], dtype=np.float32),
        timestamps_us=np.array([], dtype=np.int64),
    )
    cb = ContentBasedRecommender()
    cb.item_ids = np.array(items, dtype=np.int64)
    cb.embeddings = np.eye(len(items), dtype=np.float32)
    cb._item_index = {iid: idx for idx, iid in enumerate(items)}
    svc.content_recommender = cb
    svc.orchestrator = CandidateGenerationOrchestrator(
        generators={"popularity": _MockGen("popularity", items)},
        config=CandidatePoolConfig(max_candidates=20),
    )
    svc.feature_extractor = RankingFeatureExtractor(
        stats_store=HistoricalStatisticsStore.from_interactions([])
    )
    svc.ranker = Phase5FusionRanker()
    svc.engine = RankedRecommendationEngine(
        orchestrator=svc.orchestrator,
        feature_extractor=svc.feature_extractor,
        ranker=svc.ranker,
    )
    svc.candidate_generator_ready = True
    svc.ranking_model_ready = True
    svc.feature_extractor_ready = True
    svc.product_catalog_ready = True
    return svc


def _p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(int(0.95 * (len(s) - 1)), len(s) - 1)]


def run_api_benchmarks() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    # 1. Mock-model ASGI HTTP overhead benchmark (isolates FastAPI/Pydantic serialization cost)
    mock_settings = ApiSettings(load_models_on_startup=False)
    mock_svc = _build_mock_service(mock_settings)
    with TestClient(create_app(mock_settings, model_service=mock_svc)) as mock_client:
        mock_lats: list[float] = []
        for idx in range(50):
            t0 = time.perf_counter()
            r = mock_client.get(f"/recommendations/{1000 + idx}?k=10")
            assert r.status_code == 200
            mock_lats.append((time.perf_counter() - t0) * 1000.0)
        rows.append(
            {
                "benchmark_type": "mock_asgi_overhead",
                "endpoint": "GET /recommendations/{user_id} (k=10)",
                "n_requests": len(mock_lats),
                "mean_ms": statistics.mean(mock_lats),
                "p50_ms": statistics.median(mock_lats),
                "p95_ms": _p95(mock_lats),
                "throughput_req_per_sec": 1000.0 / statistics.mean(mock_lats),
                "peak_traced_mb": 0.0,
                "startup_seconds": 0.0,
            }
        )

    # 2. Full real-artifact end-to-end HTTP benchmark
    t_start = time.perf_counter()
    real_app = create_app()
    with TestClient(real_app) as client:
        startup_s = time.perf_counter() - t_start
        ms = real_app.state.model_service
        assert ms.is_ready

        # Pick deterministic warm users + cold users
        unique_warm = np.unique(ms.history_store._user_ids)[:25].tolist()
        cold_users = [990000000 + i for i in range(5)]
        eval_users = [int(u) for u in unique_warm] + cold_users
        sample_pids = list(ms.catalog._items.keys())[:20]

        health_lats: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            r = client.get("/health")
            assert r.status_code == 200
            health_lats.append((time.perf_counter() - t0) * 1000.0)

        single_lats: list[float] = []
        for uid in eval_users:
            t0 = time.perf_counter()
            r = client.get(f"/recommendations/{uid}?k=10")
            assert r.status_code == 200
            single_lats.append((time.perf_counter() - t0) * 1000.0)

        batch_lats: list[float] = []
        batch_uids = [int(u) for u in unique_warm[:20]] + cold_users
        for _ in range(4):
            t0 = time.perf_counter()
            r = client.post(
                "/recommendations/batch",
                json={"user_ids": batch_uids, "k": 10},
            )
            assert r.status_code == 200
            batch_lats.append((time.perf_counter() - t0) * 1000.0)

        tracemalloc.start()
        r_mem = client.post(
            "/recommendations/batch",
            json={"user_ids": batch_uids, "k": 10},
        )
        assert r_mem.status_code == 200
        _, batch_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sim_lats: list[float] = []
        prod_lats: list[float] = []
        for pid in sample_pids:
            t0 = time.perf_counter()
            r_p = client.get(f"/products/{pid}")
            assert r_p.status_code == 200
            prod_lats.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            r_s = client.get(f"/products/{pid}/similar?k=10")
            assert r_s.status_code == 200
            sim_lats.append((time.perf_counter() - t1) * 1000.0)

        rows.extend(
            [
                {
                    "benchmark_type": "real_end_to_end",
                    "endpoint": "GET /health",
                    "n_requests": len(health_lats),
                    "mean_ms": statistics.mean(health_lats),
                    "p50_ms": statistics.median(health_lats),
                    "p95_ms": _p95(health_lats),
                    "throughput_req_per_sec": 1000.0 / statistics.mean(health_lats),
                    "peak_traced_mb": 0.0,
                    "startup_seconds": startup_s,
                },
                {
                    "benchmark_type": "real_end_to_end",
                    "endpoint": "GET /recommendations/{user_id} (k=10, pool=200)",
                    "n_requests": len(single_lats),
                    "mean_ms": statistics.mean(single_lats),
                    "p50_ms": statistics.median(single_lats),
                    "p95_ms": _p95(single_lats),
                    "throughput_req_per_sec": 1000.0 / statistics.mean(single_lats),
                    "peak_traced_mb": 0.0,
                    "startup_seconds": startup_s,
                },
                {
                    "benchmark_type": "real_end_to_end",
                    "endpoint": "POST /recommendations/batch (25 users, k=10)",
                    "n_requests": len(batch_lats),
                    "mean_ms": statistics.mean(batch_lats),
                    "p50_ms": statistics.median(batch_lats),
                    "p95_ms": _p95(batch_lats),
                    "throughput_req_per_sec": (25.0 * 1000.0) / statistics.mean(batch_lats),
                    "peak_traced_mb": batch_peak_bytes / (1024 * 1024),
                    "startup_seconds": startup_s,
                },
                {
                    "benchmark_type": "real_end_to_end",
                    "endpoint": "GET /products/{product_id}",
                    "n_requests": len(prod_lats),
                    "mean_ms": statistics.mean(prod_lats),
                    "p50_ms": statistics.median(prod_lats),
                    "p95_ms": _p95(prod_lats),
                    "throughput_req_per_sec": 1000.0 / statistics.mean(prod_lats),
                    "peak_traced_mb": 0.0,
                    "startup_seconds": startup_s,
                },
                {
                    "benchmark_type": "real_end_to_end",
                    "endpoint": "GET /products/{product_id}/similar (k=10)",
                    "n_requests": len(sim_lats),
                    "mean_ms": statistics.mean(sim_lats),
                    "p50_ms": statistics.median(sim_lats),
                    "p95_ms": _p95(sim_lats),
                    "throughput_req_per_sec": 1000.0 / statistics.mean(sim_lats),
                    "peak_traced_mb": 0.0,
                    "startup_seconds": startup_s,
                },
            ]
        )

    out_path = REPORTS_DIR / "api_performance_benchmark.csv"
    pl.DataFrame(rows).write_csv(out_path)
    print(f"API benchmark saved to {out_path}")
    for row in rows:
        print(
            f"  [{row['benchmark_type']}] {row['endpoint']}: "
            f"mean={row['mean_ms']:.2f}ms p50={row['p50_ms']:.2f}ms p95={row['p95_ms']:.2f}ms "
            f"tput={row['throughput_req_per_sec']:.1f}/s"
        )


if __name__ == "__main__":
    run_api_benchmarks()
