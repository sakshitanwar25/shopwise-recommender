from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
)
from src.features.categories import load_item_categories
from src.recommenders.popularity import PopularityRecommender

DEFAULT_TRAIN_PATH = Path("data/processed/train_interactions.parquet")
DEFAULT_ITEMS_PATH = Path("data/processed/enriched_items.parquet")
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/item_embeddings_v2.parquet")
DEFAULT_IICF_DIR = Path("data/models/item_item_cf")
DEFAULT_ALS_DIR = Path("data/models/implicit_als")


def load_train_rows(train_path: Path = DEFAULT_TRAIN_PATH) -> list[dict[str, object]]:
    """Load preprocessed training interactions in evaluation-compatible dict form."""
    return (
        pl.read_parquet(train_path)
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )


def load_item_metadata(
    items_path: Path = DEFAULT_ITEMS_PATH,
) -> tuple[dict[int, str], dict[int, dict[str, object]]]:
    """Load stable category mapping and lightweight per-item metadata dictionary."""
    categories = load_item_categories(items_path=items_path)
    df = pl.read_parquet(items_path).select(["item_id", "inferred_category"])
    meta = {
        int(row["item_id"]): {"inferred_category": str(row["inferred_category"])}
        for row in df.to_dicts()
    }
    return categories, meta


def build_default_orchestrator(
    *,
    train_rows: Sequence[dict[str, object]] | None = None,
    config: CandidatePoolConfig | None = None,
    items_path: Path = DEFAULT_ITEMS_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    iicf_dir: Path = DEFAULT_IICF_DIR,
    als_dir: Path = DEFAULT_ALS_DIR,
) -> CandidateGenerationOrchestrator:
    """Assemble the multi-source orchestrator from existing Phase 1-4 models/artifacts."""
    rows = list(train_rows) if train_rows is not None else load_train_rows()
    item_categories, item_metadata = load_item_metadata(items_path=items_path)

    popularity_rec = PopularityRecommender().fit(rows, item_categories=item_categories)
    pop_gen = PopularityCandidateGenerator(
        popularity_rec,
        item_categories=item_categories,
        infer_category_from_history=True,
    )
    cb_gen = ContentBasedCandidateGenerator.from_embeddings(
        embeddings_path=embeddings_path,
        batch_size=64,
    )
    iicf_gen = ItemItemCFCandidateGenerator.from_artifact(iicf_dir)
    als_gen = ImplicitALSCandidateGenerator.from_artifact(als_dir)

    return CandidateGenerationOrchestrator(
        generators={
            "popularity": pop_gen,
            "content_based": cb_gen,
            "item_item_cf": iicf_gen,
            "implicit_als": als_gen,
        },
        config=config or CandidatePoolConfig(),
        item_metadata=item_metadata,
        fallback_generator=pop_gen,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate unified multi-source candidates for a ShopWise user."
    )
    parser.add_argument("--user-id", type=int, required=True, help="Deterministic user ID.")
    parser.add_argument("--max-candidates", type=int, default=50, help="Candidate pool cap.")
    parser.add_argument(
        "--fusion-strategy",
        choices=["rrf", "minmax_weighted", "rank_weighted", "union"],
        default="rrf",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config overriding pool settings.",
    )
    parser.add_argument("--top-print", type=int, default=10, help="Candidates to display.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = (
        CandidatePoolConfig.from_yaml(args.config)
        if args.config is not None
        else CandidatePoolConfig(
            max_candidates=args.max_candidates,
            fusion_strategy=args.fusion_strategy,
        )
    )
    train_rows = load_train_rows()
    user_history = [row for row in train_rows if int(row["user_id"]) == args.user_id]
    orchestrator = build_default_orchestrator(train_rows=train_rows, config=cfg)

    result = orchestrator.generate_for_user(user_id=args.user_id, history=user_history)
    payload = {
        "user_id": result.user_id,
        "history_len": len(user_history),
        "total_raw_candidates": result.total_raw_candidates,
        "total_unique_candidates": result.total_unique_candidates,
        "used_fallback": result.used_fallback,
        "fallback_source": result.fallback_source,
        "total_latency_ms": round(result.total_latency_ms, 3),
        "source_info": {
            name: {
                "status": info.status,
                "num_candidates": info.num_candidates,
                "latency_ms": round(info.latency_ms, 3),
                "error": info.error,
            }
            for name, info in result.source_info.items()
        },
        "top_candidates": [
            {
                "item_id": cand.item_id,
                "score": round(cand.score, 6),
                "sources": cand.sources,
                "source_scores": {k: round(v, 6) for k, v in cand.source_scores.items()},
                "source_ranks": cand.source_ranks,
                "category": cand.metadata.get("inferred_category"),
            }
            for cand in result.candidates[: args.top_print]
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
