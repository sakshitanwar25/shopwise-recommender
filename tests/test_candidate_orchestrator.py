from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidateGenerator,
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
    SourceCandidate,
    SourceConfig,
)
from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

REF_TS = datetime(2026, 1, 1, tzinfo=UTC)


def _row(
    user_id: int,
    item_id: int,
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
    }


def _build_all_generators(tmp_path: Path) -> dict[str, CandidateGenerator]:
    interactions = [
        _row(1, 101, rating=5.0, days_ago=1),
        _row(1, 102, rating=5.0, days_ago=1),
        _row(2, 101, rating=5.0, days_ago=2),
        _row(2, 102, rating=5.0, days_ago=2),
        _row(2, 103, rating=5.0, days_ago=1),
        _row(3, 102, rating=5.0, days_ago=3),
        _row(3, 104, rating=5.0, days_ago=1),
        _row(4, 103, rating=4.0, days_ago=1),
        _row(4, 105, rating=5.0, days_ago=0),
        _row(5, 106, rating=1.0, days_ago=1),
    ]
    emb_path = tmp_path / "emb.parquet"
    pl.DataFrame(
        {
            "item_id": [101, 102, 103, 104, 105, 106],
            "embedding_0": [1.0, 0.9, 0.2, 0.0, 0.1, -0.5],
            "embedding_1": [0.0, 0.4358899, 0.9797959, 1.0, 0.9949874, 0.8660254],
        }
    ).write_parquet(emb_path)

    pop = PopularityRecommender().fit(interactions)
    matrix_data = build_interaction_matrix(interactions, weighting="confidence_weighted")
    iicf = ItemItemCFRecommender(min_cooccurrence=1, shrinkage=0.0).fit(matrix_data)
    als = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=6, random_state=42
    ).fit(matrix_data)

    return {
        "popularity": PopularityCandidateGenerator(pop),
        "content_based": ContentBasedCandidateGenerator.from_embeddings(emb_path),
        "item_item_cf": ItemItemCFCandidateGenerator(iicf),
        "implicit_als": ImplicitALSCandidateGenerator(als),
    }


class _FailingGenerator(CandidateGenerator):
    def __init__(self, name: str = "broken") -> None:
        super().__init__(name=name)

    def generate(
        self,
        user_id: int,
        k: int = 100,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> list[SourceCandidate]:
        raise RuntimeError("simulated retrieval error")


class _EmptyGenerator(CandidateGenerator):
    def __init__(self, name: str = "empty_src") -> None:
        super().__init__(name=name)

    def generate(
        self,
        user_id: int,
        k: int = 100,
        *,
        history: Sequence[object] | None = None,
        context: Mapping[str, Any] | None = None,
        exclude_seen: bool = True,
        allowed_items: set[int] | None = None,
    ) -> list[SourceCandidate]:
        return []


@pytest.mark.parametrize(
    "enabled_sources",
    [
        {"popularity", "content_based"},
        {"content_based", "item_item_cf"},
        {"item_item_cf", "implicit_als"},
        {"popularity", "content_based", "item_item_cf", "implicit_als"},
    ],
)
def test_orchestrator_source_combinations_and_batch_parity(
    tmp_path: Path,
    enabled_sources: set[str],
) -> None:
    generators = _build_all_generators(tmp_path)
    cfg = CandidatePoolConfig(
        sources={
            name: SourceConfig(enabled=(name in enabled_sources), top_n=5, weight=1.0)
            for name in generators
        },
        max_candidates=4,
        fusion_strategy="rrf",
    )
    orchestrator = CandidateGenerationOrchestrator(generators=generators, config=cfg)

    history = [_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)]
    single = orchestrator.generate_for_user(user_id=1, history=history)
    batch = orchestrator.generate_batch(user_histories={1: history})[1]

    assert [c.item_id for c in single.candidates] == [c.item_id for c in batch.candidates]
    assert all(c.item_id not in {101, 102} for c in single.candidates)
    assert len(single.candidates) <= 4
    for name in generators:
        expected_status = {"ok", "empty"} if name in enabled_sources else {"skipped"}
        assert single.source_info[name].status in expected_status


def test_orchestrator_cold_start_fallback_and_edge_cases(tmp_path: Path) -> None:
    generators = _build_all_generators(tmp_path)
    # Personalized sources active, popularity reserved as fallback (or enabled via fallback).
    cfg = CandidatePoolConfig(
        sources={
            "popularity": SourceConfig(enabled=False, top_n=5),
            "content_based": SourceConfig(enabled=True, top_n=5),
            "item_item_cf": SourceConfig(enabled=True, top_n=5),
            "implicit_als": SourceConfig(enabled=True, top_n=5),
        },
        max_candidates=4,
        enable_fallback=True,
        fallback_source="popularity",
        min_candidates_before_fallback=1,
    )
    orchestrator = CandidateGenerationOrchestrator(
        generators=generators,
        config=cfg,
        fallback_generator=generators["popularity"],
    )

    # Unknown user with empty history -> fallback triggers cleanly.
    cold = orchestrator.generate_for_user(user_id=999999, history=[])
    assert cold.used_fallback is True
    assert cold.fallback_source == "popularity"
    assert len(cold.candidates) == 4
    assert all(c.metadata.get("is_fallback") is True for c in cold.candidates)

    # Negative-only history -> personalized sources yield empty -> popularity fallback triggers.
    neg_only = orchestrator.generate_for_user(
        user_id=5,
        history=[_row(5, 106, rating=1.0)],
    )
    assert neg_only.used_fallback is True
    assert all(c.item_id != 106 for c in neg_only.candidates)

    # Batch mode triggers same fallback cleanly for cold users alongside warm users.
    warm_hist = [_row(1, 101, rating=5.0), _row(1, 102, rating=5.0)]
    batch = orchestrator.generate_batch({1: warm_hist, 999999: []})
    assert batch[1].used_fallback is False
    assert batch[999999].used_fallback is True
    assert len(batch[999999].candidates) == 4


def test_orchestrator_failure_policies_and_all_empty_pool(tmp_path: Path) -> None:
    generators = _build_all_generators(tmp_path)
    generators["broken"] = _FailingGenerator()

    isolate_cfg = CandidatePoolConfig(
        sources={
            "broken": SourceConfig(enabled=True, top_n=5),
            "popularity": SourceConfig(enabled=True, top_n=5),
        },
        failure_policy="isolate",
        max_candidates=3,
    )
    orch = CandidateGenerationOrchestrator(generators=generators, config=isolate_cfg)
    res = orch.generate_for_user(user_id=999, history=[])
    assert res.source_info["broken"].status == "failed"
    assert "RuntimeError" in (res.source_info["broken"].error or "")
    assert len(res.candidates) == 3

    fail_fast_cfg = CandidatePoolConfig(
        sources={"broken": SourceConfig(enabled=True, top_n=5)},
        failure_policy="fail_fast",
    )
    with pytest.raises(RuntimeError):
        orch.generate_for_user(user_id=999, history=[], config_override=fail_fast_cfg)

    # All candidate sources returning empty -> safe empty pool.
    empty_orch = CandidateGenerationOrchestrator(
        generators={"empty": _EmptyGenerator()},
        config=CandidatePoolConfig(
            sources={"empty": SourceConfig(enabled=True, top_n=5)},
            enable_fallback=False,
        ),
    )
    empty_res = empty_orch.generate_for_user(user_id=1, history=[])
    assert empty_res.candidates == []
    assert empty_res.total_unique_candidates == 0


def test_pool_config_yaml_loading(tmp_path: Path) -> None:
    yaml_path = tmp_path / "pool.yaml"
    yaml_path.write_text(
        """
max_candidates: 150
fusion_strategy: minmax_weighted
rrf_k: 40
failure_policy: fail_fast
sources:
  popularity:
    enabled: true
    top_n: 80
    weight: 0.5
  implicit_als:
    enabled: true
    top_n: 120
    weight: 1.5
""",
        encoding="utf-8",
    )
    cfg = CandidatePoolConfig.from_yaml(yaml_path)
    assert cfg.max_candidates == 150
    assert cfg.fusion_strategy == "minmax_weighted"
    assert cfg.rrf_k == 40
    assert cfg.failure_policy == "fail_fast"
    assert cfg.sources["popularity"].weight == 0.5
    assert cfg.sources["implicit_als"].top_n == 120
