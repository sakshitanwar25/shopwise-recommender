from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.services.model_service import ModelService


def test_batch_recommendations_and_limits(api_client: TestClient) -> None:
    res = api_client.post(
        "/recommendations/batch",
        json={"user_ids": [1001, 9999999, 1002], "k": 3},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_users"] == 3
    assert body["succeeded_users"] == 3
    assert body["failed_users"] == 0
    assert [r["user_id"] for r in body["results"]] == [1001, 9999999, 1002]
    assert body["results"][0]["used_fallback"] is False
    assert body["results"][1]["used_fallback"] is True

    # Empty batch rejected
    assert (
        api_client.post("/recommendations/batch", json={"user_ids": [], "k": 3}).status_code
        == 422
    )
    # Batch exceeding configured max_batch_size=5 rejected
    assert (
        api_client.post(
            "/recommendations/batch",
            json={"user_ids": [1, 2, 3, 4, 5, 6], "k": 3},
        ).status_code
        == 400
    )


def test_batch_partial_user_failure_is_isolated(
    synthetic_model_service: ModelService,
) -> None:
    orig_fn = synthetic_model_service.history_store.get_user_history  # type: ignore[union-attr]

    def _flaky_history(uid: int):
        if uid == 1002:
            raise RuntimeError("corrupt user state")
        return orig_fn(uid)

    synthetic_model_service.history_store.get_user_history = _flaky_history  # type: ignore[method-assign,union-attr]
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
    )
    with TestClient(app) as client:
        res = client.post(
            "/recommendations/batch",
            json={"user_ids": [1001, 1002, 999999], "k": 2},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["succeeded_users"] == 2
        assert body["failed_users"] == 1
        assert body["results"][0]["status"] == "ok"
        assert body["results"][1]["status"] == "error"
        assert body["results"][2]["status"] == "ok"


def test_product_details_and_similarity_endpoints(api_client: TestClient) -> None:
    prod = api_client.get("/products/2001")
    assert prod.status_code == 200
    assert prod.json()["product_id"] == 2001
    assert prod.json()["product_title"] == "Hydrating Serum"
    assert prod.json()["inferred_category"] == "Skin Care"

    # Unknown product returns 404 cleanly
    assert api_client.get("/products/99999999").status_code == 404
    assert api_client.get("/products/invalid").status_code == 422

    # Content similarity (2001 cosine closest is 2002)
    sim_content = api_client.get("/products/2001/similar?k=2&method=content")
    assert sim_content.status_code == 200
    assert sim_content.json()["method_used"] == "content_based"
    assert sim_content.json()["similar_products"][0]["product_id"] == 2002

    # Collaborative / auto similarity
    sim_cf = api_client.get("/products/2001/similar?k=2&method=collaborative")
    assert sim_cf.status_code == 200
    assert sim_cf.json()["method_used"] == "item_item_cf"
    assert sim_cf.json()["similar_products"][0]["product_id"] == 2002

    assert api_client.get("/products/99999999/similar?k=2").status_code == 404
    assert api_client.get("/products/2001/similar?k=2&method=bogus").status_code == 422
