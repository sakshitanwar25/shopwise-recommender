from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.config import ApiSettings
from src.api.main import create_app
from src.api.services.model_service import ModelService


def test_health_readiness_and_openapi_endpoints(api_client: TestClient) -> None:
    health = api_client.get("/health", headers={"X-Request-ID": "req-123"})
    assert health.status_code == 200
    assert health.headers["X-Request-ID"] == "req-123"
    assert health.json() == {
        "status": "healthy",
        "service": "shopwise-recommender",
        "version": "0.1.0",
    }

    ready = api_client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["candidate_generator"] == "ready"
    assert ready.json()["ranking_model"] == "ready"

    assert api_client.get("/docs").status_code == 200
    assert api_client.get("/redoc").status_code == 200
    openapi = api_client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/recommendations/{user_id}" in paths
    assert "/recommendations/batch" in paths
    assert "/products/{product_id}/similar" in paths


def test_readiness_returns_503_on_partial_or_missing_artifacts(
    synthetic_model_service: ModelService,
    tmp_path: Path,
) -> None:
    # 1. Candidate generator unavailable
    synthetic_model_service.candidate_generator_ready = False
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
    )
    with TestClient(app) as client:
        resp = client.get("/ready")
        assert resp.status_code == 503
        assert resp.json()["status"] == "unavailable"
        assert resp.json()["candidate_generator"] == "unavailable"

        # Health remains 200 even when models are down
        assert client.get("/health").status_code == 200
        # Recommendation requests return 503 safely
        rec_resp = client.get("/recommendations/1001?k=5")
        assert rec_resp.status_code == 503

    # 2. Startup with missing artifacts marks logical missing components without leaking paths
    missing_cfg = ApiSettings(
        train_path=tmp_path / "secret_dir" / "missing_train.parquet",
        items_path=tmp_path / "missing_items.parquet",
        embeddings_path=tmp_path / "missing_emb.parquet",
        item_item_cf_dir=tmp_path / "missing_iicf",
        implicit_als_dir=tmp_path / "missing_als",
        ranker_dir=tmp_path / "missing_ranker",
        load_models_on_startup=True,
    )
    with TestClient(create_app(missing_cfg)) as missing_client:
        r_missing = missing_client.get("/ready")
        assert r_missing.status_code == 503
        body = r_missing.json()
        assert "ranking_model" in body["missing_artifacts"]
        assert "product_catalog" in body["missing_artifacts"]
        assert "secret_dir" not in str(body)
