from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.services.model_service import ModelService


def test_get_and_post_single_user_recommendations(api_client: TestClient) -> None:
    # Warm user 1001 saw 2001 -> seen item 2001 excluded when exclude_seen=True
    get_res = api_client.get("/recommendations/1001?k=3")
    assert get_res.status_code == 200
    payload = get_res.json()
    assert payload["user_id"] == 1001
    assert payload["count"] == 3
    rec_ids = [item["product_id"] for item in payload["recommendations"]]
    assert 2001 not in rec_ids
    assert payload["recommendations"][0]["score"] is not None
    assert payload["recommendations"][0]["product_title"] is not None

    # POST parity with include_scores=False and exclude_seen=False
    post_res = api_client.post(
        "/recommendations",
        json={
            "user_id": 1001,
            "k": 4,
            "exclude_seen": False,
            "include_scores": False,
        },
    )
    assert post_res.status_code == 200
    post_body = post_res.json()
    assert post_body["count"] == 4
    assert all(item["score"] is None for item in post_body["recommendations"])

    # Cold-start unknown user receives popularity fallback cleanly
    cold_res = api_client.get("/recommendations/9999999?k=2")
    assert cold_res.status_code == 200
    cold_body = cold_res.json()
    assert cold_body["used_fallback"] is True
    assert cold_body["fallback_reason"] == "zero_history_cold_start"
    assert cold_body["count"] == 2

    # Category filtering returns strictly items from the requested category
    cat_res = api_client.post(
        "/recommendations",
        json={"user_id": 9999999, "k": 5, "category": "Fragrance & Deodorants"},
    )
    assert cat_res.status_code == 200
    cat_items = cat_res.json()["recommendations"]
    assert len(cat_items) == 1
    assert cat_items[0]["product_id"] == 2004
    assert cat_items[0]["inferred_category"] == "Fragrance & Deodorants"


def test_recommendation_validation_errors(api_client: TestClient) -> None:
    assert api_client.get("/recommendations/0?k=5").status_code == 422
    assert api_client.get("/recommendations/notanint?k=5").status_code == 422
    assert api_client.get("/recommendations/1001?k=0").status_code == 422
    assert api_client.get("/recommendations/1001?k=999").status_code == 422
    assert api_client.get("/recommendations/1001?category=InvalidCat").status_code == 400
    assert (
        api_client.post(
            "/recommendations",
            json={"user_id": -5, "k": 5},
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            "/recommendations",
            json={"user_id": 1001, "k": 5, "category": "NotReal"},
        ).status_code
        == 422
    )


def test_empty_pool_and_ranker_error_fallback(
    synthetic_model_service: ModelService,
) -> None:
    class _EmptyOrch:
        config = synthetic_model_service.orchestrator.config  # type: ignore[union-attr]

        def generate_for_user(self, user_id, **kwargs):
            from src.candidate_generation.schemas import CandidateGenerationResult

            return CandidateGenerationResult(
                user_id=user_id,
                candidates=[],
                source_info={},
                used_fallback=False,
                fallback_source=None,
                total_raw_candidates=0,
                total_unique_candidates=0,
                total_latency_ms=0.1,
            )

    synthetic_model_service.engine.orchestrator = _EmptyOrch()  # type: ignore[assignment,union-attr]
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
    )
    with TestClient(app) as client:
        res = client.get("/recommendations/1001?k=5")
        assert res.status_code == 200
        assert res.json()["count"] == 0
        assert res.json()["used_fallback"] is True
        assert res.json()["fallback_reason"] == "empty_candidate_pool"
