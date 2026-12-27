from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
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
    ContentBasedCandidateGenerator,
    PopularityCandidateGenerator,
    SourceConfig,
)
from src.ranking import (
    HistoricalStatisticsStore,
    RankedRecommendationEngine,
    RankingFeatureExtractor,
    WeightedLinearRanker,
)
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

REF_TS = datetime(2026, 1, 10, tzinfo=UTC)


def _row(
    uid: int,
    iid: int,
    *,
    rating: float = 5.0,
    days_ago: int = 1,
) -> dict[str, object]:
    return {
        "user_id": uid,
        "item_id": iid,
        "event_type": "review",
        "rating": rating,
        "event_ts": REF_TS - timedelta(days=days_ago),
    }


def build_synthetic_model_service(tmp_path: Path) -> ModelService:
    """Construct a fast, realistic in-memory ModelService for API unit tests."""
    train_rows = [
        _row(1001, 2001, rating=5.0, days_ago=3),
        _row(1002, 2001, rating=5.0, days_ago=4),
        _row(1002, 2002, rating=5.0, days_ago=2),
        _row(1003, 2003, rating=5.0, days_ago=1),
        _row(1004, 2004, rating=4.0, days_ago=1),
    ]
    categories = {
        2001: "Skin Care",
        2002: "Skin Care",
        2003: "Hair Care & Styling",
        2004: "Fragrance & Deodorants",
    }

    emb_path = tmp_path / "emb.parquet"
    pl.DataFrame(
        {
            "item_id": [2001, 2002, 2003, 2004],
            "embedding_0": [1.0, 0.95, 0.1, 0.0],
            "embedding_1": [0.0, 0.3122499, 0.9949874, 1.0],
        }
    ).write_parquet(emb_path)

    items_path = tmp_path / "items.parquet"
    pl.DataFrame(
        {
            "item_id": [2001, 2002, 2003, 2004],
            "source_item_id": ["B001", "B002", "B003", "B004"],
            "product_title": [
                "Hydrating Serum",
                "Moisturizing Cream",
                "Argan Shampoo",
                "Citrus Mist",
            ],
            "product_description": ["Desc 1", "Desc 2", "", "Desc 4"],
            "product_features": ["F1", "F2", "F3", ""],
            "main_category": ["All Beauty"] * 4,
            "product_details": ["D1", "D2", "D3", "D4"],
            "price": [19.99, 24.50, None, 32.00],
            "average_rating": [4.8, 4.7, 4.5, 4.2],
            "rating_number": [120, 95, 40, 15],
            "inferred_category": [
                "Skin Care",
                "Skin Care",
                "Hair Care & Styling",
                "Fragrance & Deodorants",
            ],
        }
    ).write_parquet(items_path)

    catalog = ProductCatalog.from_parquet(items_path)
    history_df = pl.DataFrame(train_rows)
    history_store = CompactHistoryStore.from_dataframe(history_df)

    pop_rec = PopularityRecommender().fit(train_rows, item_categories=categories)
    pop_gen = PopularityCandidateGenerator(
        pop_rec,
        item_categories=categories,
        infer_category_from_history=True,
    )
    cb_gen = ContentBasedCandidateGenerator.from_embeddings(emb_path)

    iicf = ItemItemCFRecommender(min_cooccurrence=1, shrinkage=0.0).fit(train_rows)

    orchestrator = CandidateGenerationOrchestrator(
        generators={"popularity": pop_gen, "content_based": cb_gen},
        config=CandidatePoolConfig(
            sources={
                "popularity": SourceConfig(enabled=True, top_n=4, weight=1.0),
                "content_based": SourceConfig(enabled=True, top_n=4, weight=1.5),
            },
            max_candidates=4,
            fusion_strategy="rrf",
        ),
        fallback_generator=pop_gen,
    )

    stats = HistoricalStatisticsStore.from_interactions(
        train_rows, item_categories=categories
    )
    extractor = RankingFeatureExtractor(
        stats_store=stats,
        item_metadata=catalog.static_meta,
        content_recommender=cb_gen.recommender,
    )

    ranker = WeightedLinearRanker()

    settings = ApiSettings(
        _env_file=None,
        load_models_on_startup=False,
        api_auth_enabled=False,
        rate_limit_enabled=False,
        max_k=20,
        max_batch_size=5,
        default_pool_size=4,
    )
    svc = ModelService(settings)
    svc.catalog = catalog
    svc.history_store = history_store
    svc.popularity_recommender = pop_rec
    svc.content_recommender = cb_gen.recommender
    svc.item_item_cf_recommender = iicf
    svc.orchestrator = orchestrator
    svc.feature_extractor = extractor
    svc.ranker = ranker
    svc.engine = RankedRecommendationEngine(
        orchestrator=orchestrator,
        feature_extractor=extractor,
        ranker=ranker,
        cold_start_policy="preserve_phase5",
    )
    svc.candidate_generator_ready = True
    svc.ranking_model_ready = True
    svc.feature_extractor_ready = True
    svc.product_catalog_ready = True
    assert np.all(np.isfinite(svc.content_recommender.embeddings))
    return svc


@pytest.fixture
def synthetic_model_service(tmp_path: Path) -> ModelService:
    return build_synthetic_model_service(tmp_path)


@pytest.fixture
def api_client(synthetic_model_service: ModelService) -> TestClient:
    app = create_app(
        synthetic_model_service.settings,
        model_service=synthetic_model_service,
    )
    with TestClient(app) as client:
        yield client
