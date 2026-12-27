from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.config import ApiSettings
from src.api.main import create_app


def test_api_settings_env_and_docker_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPWISE_MAX_K", "50")
    monkeypatch.setenv("SHOPWISE_MAX_BATCH_SIZE", "25")
    monkeypatch.setenv("SHOPWISE_LOG_LEVEL", "WARNING")
    cfg = ApiSettings()
    assert cfg.max_k == 50
    assert cfg.max_batch_size == 25
    assert cfg.log_level == "WARNING"

    dockerfile = Path("Dockerfile")
    dockerignore = Path(".dockerignore")
    compose = Path("docker-compose.yml")
    assert dockerfile.exists()
    assert dockerignore.exists()
    assert compose.exists()

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "uvicorn" in df_text
    assert "src.api.main:app" in df_text
    assert "USER shopwise" in df_text
    assert "HEALTHCHECK" in df_text

    di_text = dockerignore.read_text(encoding="utf-8")
    assert "data/" in di_text
    assert ".venv" in di_text


@pytest.mark.skipif(
    not Path("data/models/best_ranker/model.pkl").exists()
    or not Path("data/processed/train_interactions.parquet").exists()
    or not Path("data/processed/enriched_items.parquet").exists()
    or not Path("data/processed/item_embeddings_v2.parquet").exists(),
    reason="Real pretrained model and processed dataset artifacts unavailable",
)
def test_real_artifact_api_end_to_end_smoke() -> None:
    app = create_app(
        ApiSettings(
            _env_file=None,
            api_auth_enabled=False,
            rate_limit_enabled=False,
        )
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        uid = int(app.state.model_service.history_store._user_ids[0])
        rec = client.get(f"/recommendations/{uid}?k=5")
        assert rec.status_code == 200
        assert rec.json()["count"] <= 5
