from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
    SourceConfig,
)
from src.evaluation.evaluator import evaluate_recommender
from src.evaluation.metrics import recall_at_k
from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

REF_TS = datetime(2026, 1, 1, tzinfo=UTC)


def _row(
    user_id: int,
    item_id: int,
    split: str,
    *,
    rating: float = 5.0,
    days_ago: int = 0,
) -> dict[str, object]:
    return {
        "user_id": user_id,
        "item_id": item_id,
        "event_type": "review",
        "rating": rating,
        "event_ts": REF_TS - timedelta(days=days_ago),
        "split": split,
    }


def test_candidate_generation_integrates_with_phase2_evaluator(tmp_path: Path) -> None:
    interactions = [
        _row(1, 101, "train", days_ago=5),
        _row(1, 102, "train", days_ago=4),
        _row(2, 101, "train", days_ago=4),
        _row(2, 102, "train", days_ago=3),
        _row(2, 103, "train", days_ago=2),
        _row(3, 102, "train", days_ago=4),
        _row(3, 104, "train", days_ago=2),
        _row(4, 103, "train", days_ago=3),
        _row(4, 105, "train", days_ago=1),
        _row(1, 103, "validation", days_ago=0),
        _row(3, 101, "validation", days_ago=0),
    ]
    train_rows = [r for r in interactions if r["split"] == "train"]

    emb_path = tmp_path / "emb.parquet"
    pl.DataFrame(
        {
            "item_id": [101, 102, 103, 104, 105],
            "embedding_0": [1.0, 0.9, 0.7, 0.2, 0.1],
            "embedding_1": [0.0, 0.4358899, 0.7141428, 0.9797959, 0.9949874],
        }
    ).write_parquet(emb_path)

    pop = PopularityRecommender().fit(train_rows)
    matrix_data = build_interaction_matrix(train_rows, weighting="confidence_weighted")
    iicf = ItemItemCFRecommender(min_cooccurrence=1, shrinkage=0.0).fit(matrix_data)
    als = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=6, random_state=42
    ).fit(matrix_data)

    orchestrator = CandidateGenerationOrchestrator(
        generators={
            "popularity": PopularityCandidateGenerator(pop),
            "content_based": ContentBasedCandidateGenerator.from_embeddings(emb_path),
            "item_item_cf": ItemItemCFCandidateGenerator(iicf),
            "implicit_als": ImplicitALSCandidateGenerator(als),
        },
        config=CandidatePoolConfig(
            sources={
                "popularity": SourceConfig(enabled=True, top_n=4, weight=1.0),
                "content_based": SourceConfig(enabled=True, top_n=4, weight=1.0),
                "item_item_cf": SourceConfig(enabled=True, top_n=4, weight=1.0),
                "implicit_als": SourceConfig(enabled=True, top_n=4, weight=1.0),
            },
            max_candidates=4,
            fusion_strategy="rrf",
        ),
    )

    def _batch_fn(histories, k: int):
        cfg_k = CandidatePoolConfig(
            sources=orchestrator.config.sources,
            max_candidates=k,
            fusion_strategy="rrf",
        )
        out = orchestrator.generate_batch(histories, config_override=cfg_k)
        return {uid: [c.item_id for c in res.candidates] for uid, res in out.items()}

    eval_res = evaluate_recommender(
        interactions=interactions,
        recommender=lambda u, h, k: [
            c.item_id for c in orchestrator.generate_for_user(u, history=h).candidates[:k]
        ],
        k=3,
        evaluation_split="validation",
        batch_recommender=_batch_fn,
    )
    assert eval_res.users_evaluated == 2
    assert eval_res.recall_at_k > 0.0
    assert recall_at_k([103, 104, 105], {103}, k=3) == pytest.approx(1.0)


@pytest.mark.skipif(
    not Path("data/models/implicit_als/config.json").exists()
    or not Path("data/models/item_item_cf/config.json").exists()
    or not Path("data/processed/item_embeddings_v2.parquet").exists()
    or not Path("data/processed/train_interactions.parquet").exists(),
    reason="Pretrained project artifacts not available in environment",
)
def test_real_artifact_smoke_integration() -> None:
    iicf_gen = ItemItemCFCandidateGenerator.from_artifact(Path("data/models/item_item_cf"))
    als_gen = ImplicitALSCandidateGenerator.from_artifact(Path("data/models/implicit_als"))
    cb_gen = ContentBasedCandidateGenerator.from_embeddings(
        Path("data/processed/item_embeddings_v2.parquet"),
        batch_size=16,
    )
    data = iicf_gen.recommender.interaction_data
    assert data is not None
    sample_uid = int(data.user_ids[0])
    sample_seen = [{"item_id": iid, "rating": 5.0, "event_ts": REF_TS} for iid in data.user_seen_items(sample_uid)]

    orch = CandidateGenerationOrchestrator(
        generators={
            "content_based": cb_gen,
            "item_item_cf": iicf_gen,
            "implicit_als": als_gen,
        },
        config=CandidatePoolConfig(max_candidates=20, fusion_strategy="rrf"),
    )
    res = orch.generate_for_user(user_id=sample_uid, history=sample_seen)
    assert len(res.candidates) <= 20
    assert len({c.item_id for c in res.candidates}) == len(res.candidates)
