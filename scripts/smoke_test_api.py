from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from src.api.main import create_app


def run_smoke_test() -> None:
    t0 = time.perf_counter()
    app = create_app()
    with TestClient(app) as client:
        startup_s = time.perf_counter() - t0
        health = client.get("/health")
        assert health.status_code == 200, health.text

        ready = client.get("/ready")
        assert ready.status_code == 200, ready.text

        docs = client.get("/docs")
        redoc = client.get("/redoc")
        openapi = client.get("/openapi.json")
        assert docs.status_code == 200
        assert redoc.status_code == 200
        assert openapi.status_code == 200

        model_service = app.state.model_service
        warm_uid = int(model_service.history_store._user_ids[0])
        sample_pid = next(iter(model_service.catalog._items))

        get_warm = client.get(f"/recommendations/{warm_uid}?k=5")
        assert get_warm.status_code == 200, get_warm.text

        post_cold = client.post(
            "/recommendations",
            json={"user_id": 999999999999, "k": 5, "exclude_seen": True},
        )
        assert post_cold.status_code == 200, post_cold.text

        batch = client.post(
            "/recommendations/batch",
            json={"user_ids": [warm_uid, 999999999999], "k": 5},
        )
        assert batch.status_code == 200, batch.text

        product = client.get(f"/products/{sample_pid}")
        assert product.status_code == 200, product.text

        similar = client.get(f"/products/{sample_pid}/similar?k=5&method=auto")
        assert similar.status_code == 200, similar.text

        summary = {
            "startup_seconds": round(startup_s, 2),
            "health": health.json(),
            "ready": ready.json(),
            "warm_user_sample": get_warm.json(),
            "cold_user_sample": post_cold.json(),
            "batch_summary": {
                "total_users": batch.json()["total_users"],
                "succeeded_users": batch.json()["succeeded_users"],
                "total_latency_ms": batch.json()["total_latency_ms"],
            },
            "product_sample": {
                "product_id": product.json()["product_id"],
                "product_title": product.json()["product_title"],
                "inferred_category": product.json()["inferred_category"],
            },
            "similar_sample": {
                "product_id": similar.json()["product_id"],
                "method_used": similar.json()["method_used"],
                "count": similar.json()["count"],
                "top_match": similar.json()["similar_products"][0]
                if similar.json()["similar_products"]
                else None,
            },
            "openapi_paths": sorted(openapi.json()["paths"].keys()),
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_smoke_test()
