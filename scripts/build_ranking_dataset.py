from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import polars as pl

from scripts.generate_candidates import (
    DEFAULT_ALS_DIR,
    DEFAULT_EMBEDDINGS_PATH,
    DEFAULT_IICF_DIR,
    DEFAULT_ITEMS_PATH,
    DEFAULT_TRAIN_PATH,
)
from src.candidate_generation import (
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    MergedCandidate,
    PopularityCandidateGenerator,
    SourceConfig,
    merge_candidates,
)
from src.candidate_generation.base import extract_seen_items
from src.features.categories import load_item_categories
from src.features.interaction_matrix import build_interaction_matrix
from src.ranking import (
    HistoricalStatisticsStore,
    RankingDatasetConfig,
    RankingFeatureExtractor,
    build_ranking_dataset,
    load_static_item_metadata,
)
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
TEST_PATH = Path("data/processed/test_interactions.parquet")
OUTPUT_DIR = Path("data/models/ranking_datasets")
REPORTS_DIR = Path("reports/phase-6")


def _load_split_rows(path: Path) -> list[dict[str, object]]:
    return (
        pl.read_parquet(path)
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )


def _group_by_user(rows: list[dict[str, object]]) -> dict[int, list[dict[str, object]]]:
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["user_id"])].append(row)
    return dict(grouped)


def _default_weighted_rrf_config(pool_k: int) -> CandidatePoolConfig:
    return CandidatePoolConfig(
        sources={
            "popularity": SourceConfig(enabled=True, top_n=pool_k, weight=1.2),
            "content_based": SourceConfig(enabled=True, top_n=pool_k, weight=1.5),
            "item_item_cf": SourceConfig(enabled=True, top_n=pool_k, weight=0.7),
            "implicit_als": SourceConfig(enabled=True, top_n=pool_k, weight=0.8),
        },
        max_candidates=pool_k,
        fusion_strategy="rrf",
        rrf_k=60,
        exclude_seen=True,
        enable_fallback=True,
        fallback_source="popularity",
        min_candidates_before_fallback=1,
    )


def _retrieve_merged_pools_sequential(
    *,
    split_tag: str,
    user_histories: dict[int, list[dict[str, object]]],
    pop_gen: PopularityCandidateGenerator,
    cb_rec: ContentBasedRecommender,
    iicf_rec: ItemItemCFRecommender,
    als_rec: ImplicitMFRecommender,
    pool_cfg: CandidatePoolConfig,
) -> dict[int, list[MergedCandidate]]:
    """Retrieve Phase 5 multi-source candidates using sequential generators."""
    k = pool_cfg.max_candidates
    t_s = time.perf_counter()
    pop_out = pop_gen.generate_batch(user_histories, k=k, exclude_seen=True)
    print(f"  [{split_tag}] popularity: {time.perf_counter() - t_s:.1f}s", flush=True)

    t_s = time.perf_counter()
    cb_gen = ContentBasedCandidateGenerator(cb_rec, batch_size=256)
    cb_out = cb_gen.generate_batch(user_histories, k=k, exclude_seen=True)
    print(f"  [{split_tag}] content_based: {time.perf_counter() - t_s:.1f}s", flush=True)

    t_s = time.perf_counter()
    iicf_gen = ItemItemCFCandidateGenerator(iicf_rec)
    iicf_out = iicf_gen.generate_batch(user_histories, k=k, exclude_seen=True)
    print(f"  [{split_tag}] item_item_cf: {time.perf_counter() - t_s:.1f}s", flush=True)

    t_s = time.perf_counter()
    als_gen = ImplicitALSCandidateGenerator(als_rec)
    als_out = als_gen.generate_batch(user_histories, k=k, exclude_seen=True)
    print(f"  [{split_tag}] implicit_als: {time.perf_counter() - t_s:.1f}s", flush=True)

    t_s = time.perf_counter()
    weights = {name: src.weight for name, src in pool_cfg.sources.items()}
    merged_by_user: dict[int, list[MergedCandidate]] = {}

    for uid, hist in user_histories.items():
        seen = extract_seen_items(hist)
        per_src = {
            "popularity": pop_out.get(uid, []),
            "content_based": cb_out.get(uid, []),
            "item_item_cf": iicf_out.get(uid, []),
            "implicit_als": als_out.get(uid, []),
        }
        merged_by_user[uid] = merge_candidates(
            per_src,
            max_candidates=k,
            fusion_strategy=pool_cfg.fusion_strategy,
            source_weights=weights,
            rrf_k=pool_cfg.rrf_k,
            seen_items=seen,
            exclude_seen=True,
        )
    print(f"  [{split_tag}] merge: {time.perf_counter() - t_s:.1f}s", flush=True)
    return merged_by_user


def build_all_datasets() -> None:
    t0 = time.perf_counter()
    cfg = RankingDatasetConfig()
    pool_cfg = _default_weighted_rrf_config(cfg.candidate_pool_size)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading catalog metadata and static item embeddings...", flush=True)
    item_categories = load_item_categories(DEFAULT_ITEMS_PATH)
    item_metadata = load_static_item_metadata(DEFAULT_ITEMS_PATH)
    cb_rec = ContentBasedRecommender(DEFAULT_EMBEDDINGS_PATH).fit()

    print("Loading train interactions for internal chronological sub-split...", flush=True)
    train_df_sorted = pl.read_parquet(DEFAULT_TRAIN_PATH).sort(
        ["event_ts", "user_id", "item_id"]
    )
    cut_idx = int(len(train_df_sorted) * cfg.train_base_fraction)
    train_base_rows = (
        train_df_sorted[:cut_idx]
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )
    train_target_rows = (
        train_df_sorted[cut_idx:]
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )
    del train_df_sorted
    gc.collect()

    base_by_user = _group_by_user(train_base_rows)
    target_by_user = _group_by_user(train_target_rows)
    ltr_train_uids = sorted(set(base_by_user) & set(target_by_user))
    ltr_train_histories = {uid: base_by_user[uid] for uid in ltr_train_uids}
    print(
        f"LTR train sub-split: base={len(train_base_rows):,}, target={len(train_target_rows):,}, warm_users={len(ltr_train_uids):,}",
        flush=True,
    )

    print("Fitting base models strictly on train_base for LTR training data...", flush=True)
    base_pop_rec = PopularityRecommender().fit(train_base_rows, item_categories=item_categories)
    base_pop_gen = PopularityCandidateGenerator(base_pop_rec, name="popularity")
    base_matrix = build_interaction_matrix(
        train_base_rows,
        weighting="confidence_weighted",
        min_positive_rating=cfg.min_positive_rating,
    )
    base_iicf = ItemItemCFRecommender(
        similarity_metric="shrinkage_cooccurrence",
        top_n_neighbors=50,
        min_cooccurrence=1,
        shrinkage=10.0,
    ).fit(base_matrix)
    base_als = ImplicitMFRecommender(
        factors=64,
        regularization=0.1,
        alpha=40.0,
        iterations=8,
        random_state=cfg.random_state,
    ).fit(base_matrix)
    print("  Fitted train_base popularity, item_item_cf, and implicit_als.", flush=True)
    del base_matrix
    gc.collect()

    base_stats = HistoricalStatisticsStore.from_interactions(
        train_base_rows,
        item_categories=item_categories,
        min_positive_rating=cfg.min_positive_rating,
        track_user_ids=set(ltr_train_uids),
    )
    del train_base_rows, base_by_user
    gc.collect()

    print("Retrieving Phase 5 candidates and building LTR training dataset...", flush=True)
    train_pools = _retrieve_merged_pools_sequential(
        split_tag="train",
        user_histories=ltr_train_histories,
        pop_gen=base_pop_gen,
        cb_rec=cb_rec,
        iicf_rec=base_iicf,
        als_rec=base_als,
        pool_cfg=pool_cfg,
    )
    train_extractor = RankingFeatureExtractor(
        stats_store=base_stats,
        item_metadata=item_metadata,
        content_recommender=cb_rec,
        als_recommender=base_als,
    )
    train_dataset = build_ranking_dataset(
        candidates_by_user=train_pools,
        target_rows_by_user=target_by_user,
        feature_extractor=train_extractor,
        histories_by_user=ltr_train_histories,
        config=cfg,
        is_training=True,
    )
    train_dataset.save(OUTPUT_DIR / "train")
    print(
        f"Saved train ranking dataset: groups={train_dataset.n_groups:,}, rows={train_dataset.n_rows:,}, positives={train_dataset.n_positives:,}",
        flush=True,
    )
    del (
        train_pools,
        train_extractor,
        base_stats,
        base_pop_rec,
        base_pop_gen,
        base_iicf,
        base_als,
        ltr_train_histories,
        train_target_rows,
        target_by_user,
    )
    gc.collect()

    # Build validation and test datasets strictly from full-train stats & Phase 2-4 models
    print("Loading full-train models and val/test splits...", flush=True)
    full_train_rows = _load_split_rows(DEFAULT_TRAIN_PATH)
    val_rows = _load_split_rows(VALIDATION_PATH)
    test_rows = _load_split_rows(TEST_PATH)

    full_train_by_user = _group_by_user(full_train_rows)
    val_by_user = _group_by_user(val_rows)
    test_by_user = _group_by_user(test_rows)

    val_warm_uids = sorted(set(full_train_by_user) & set(val_by_user))
    test_warm_uids = sorted(set(full_train_by_user) & set(test_by_user))
    val_histories = {uid: full_train_by_user[uid] for uid in val_warm_uids}
    test_histories = {uid: full_train_by_user[uid] for uid in test_warm_uids}
    del full_train_by_user

    full_pop_rec = PopularityRecommender().fit(full_train_rows, item_categories=item_categories)
    full_pop_gen = PopularityCandidateGenerator(full_pop_rec, name="popularity")
    full_iicf = ItemItemCFRecommender.load(DEFAULT_IICF_DIR)
    full_als = ImplicitMFRecommender.load(DEFAULT_ALS_DIR, fallback_recommender=None)

    full_stats = HistoricalStatisticsStore.from_interactions(
        full_train_rows,
        item_categories=item_categories,
        min_positive_rating=cfg.min_positive_rating,
        track_user_ids=set(val_warm_uids) | set(test_warm_uids),
    )
    del full_train_rows
    gc.collect()

    eval_extractor = RankingFeatureExtractor(
        stats_store=full_stats,
        item_metadata=item_metadata,
        content_recommender=cb_rec,
        als_recommender=full_als,
    )

    print(f"Retrieving and saving validation ranking dataset ({len(val_warm_uids):,} users)...", flush=True)
    val_pools = _retrieve_merged_pools_sequential(
        split_tag="validation",
        user_histories=val_histories,
        pop_gen=full_pop_gen,
        cb_rec=cb_rec,
        iicf_rec=full_iicf,
        als_rec=full_als,
        pool_cfg=pool_cfg,
    )
    val_dataset = build_ranking_dataset(
        candidates_by_user=val_pools,
        target_rows_by_user=val_by_user,
        feature_extractor=eval_extractor,
        histories_by_user=val_histories,
        config=cfg,
        is_training=False,
    )
    val_dataset.save(OUTPUT_DIR / "validation")
    print(
        f"Saved validation ranking dataset: groups={val_dataset.n_groups:,}, rows={val_dataset.n_rows:,}, positives={val_dataset.n_positives:,}",
        flush=True,
    )
    del val_pools, val_histories, val_rows, val_by_user
    gc.collect()

    print(f"Retrieving and saving test ranking dataset ({len(test_warm_uids):,} users)...", flush=True)
    test_pools = _retrieve_merged_pools_sequential(
        split_tag="test",
        user_histories=test_histories,
        pop_gen=full_pop_gen,
        cb_rec=cb_rec,
        iicf_rec=full_iicf,
        als_rec=full_als,
        pool_cfg=pool_cfg,
    )
    test_dataset = build_ranking_dataset(
        candidates_by_user=test_pools,
        target_rows_by_user=test_by_user,
        feature_extractor=eval_extractor,
        histories_by_user=test_histories,
        config=cfg,
        is_training=False,
    )
    test_dataset.save(OUTPUT_DIR / "test")
    print(
        f"Saved test ranking dataset: groups={test_dataset.n_groups:,}, rows={test_dataset.n_rows:,}, positives={test_dataset.n_positives:,}",
        flush=True,
    )

    summary = {
        "build_duration_seconds": round(time.perf_counter() - t0, 2),
        "candidate_pool_size": cfg.candidate_pool_size,
        "train_base_fraction": cfg.train_base_fraction,
        "label_policy": cfg.label_policy,
        "max_negatives_per_group": cfg.max_negatives_per_group,
        "hard_negative_fraction": cfg.hard_negative_fraction,
        "train_warm_candidate_users": len(ltr_train_uids),
        "train_groups": train_dataset.n_groups,
        "train_rows": train_dataset.n_rows,
        "train_positives": train_dataset.n_positives,
        "validation_groups": val_dataset.n_groups,
        "validation_rows": val_dataset.n_rows,
        "validation_positives": val_dataset.n_positives,
        "test_groups": test_dataset.n_groups,
        "test_rows": test_dataset.n_rows,
        "test_positives": test_dataset.n_positives,
        "n_features": len(train_dataset.feature_names),
    }
    (OUTPUT_DIR / "build_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Completed Phase 6 dataset build in {summary['build_duration_seconds']}s.", flush=True)


if __name__ == "__main__":
    build_all_datasets()
