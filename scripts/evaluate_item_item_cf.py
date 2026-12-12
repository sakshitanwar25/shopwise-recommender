from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from src.evaluation.evaluator import evaluate_recommender
from src.evaluation.metrics import (
    hit_rate_at_k,
    map_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.features.categories import load_item_categories
from src.features.interaction_matrix import (
    WeightingStrategy,
    build_interaction_matrix,
)
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.item_item_cf import (
    ItemItemCFRecommender,
    SimilarityMetric,
)
from src.recommenders.popularity import PopularityRecommender

DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports/phase-4")

TRAIN_PATH = DATA_DIR / "train_interactions.parquet"
VALIDATION_PATH = DATA_DIR / "validation_interactions.parquet"
ITEMS_PATH = DATA_DIR / "enriched_items.parquet"
EMBEDDINGS_PATH = DATA_DIR / "item_embeddings_v2.parquet"


def load_split(path: Path, split_name: str) -> list[dict[str, object]]:
    return (
        pl.read_parquet(path)
        .with_columns(pl.lit(split_name).alias("split"))
        .select(["user_id", "item_id", "event_type", "rating", "event_ts", "split"])
        .to_dicts()
    )


def evaluate_with_coverage(
    eligible_histories: dict[int, list[dict[str, object]]],
    held_out_items: dict[int, set[int]],
    batch_fn,
    total_catalog_items: int,
    train_catalog_items: int,
) -> dict[str, float | int]:
    """Compute @5/@10 ranking metrics and coverage stats on identical user set."""
    t0 = time.perf_counter()
    recs_10 = batch_fn(eligible_histories, 10)
    latency_s = time.perf_counter() - t0

    totals = {
        "p5": 0.0,
        "r5": 0.0,
        "ndcg5": 0.0,
        "hr5": 0.0,
        "p10": 0.0,
        "r10": 0.0,
        "ndcg10": 0.0,
        "map10": 0.0,
        "mrr": 0.0,
        "hr10": 0.0,
    }

    unique_rec_items: set[int] = set()
    users_with_recs = 0
    users_fewer_than_10 = 0
    users_zero_recs = 0
    total_recs_count = 0

    n_users = len(eligible_histories)
    for uid in eligible_histories:
        relevant = held_out_items[uid]
        rec_10 = list(recs_10.get(uid, []))[:10]
        rec_5 = rec_10[:5]

        totals["p5"] += precision_at_k(rec_5, relevant, 5)
        totals["r5"] += recall_at_k(rec_5, relevant, 5)
        totals["ndcg5"] += ndcg_at_k(rec_5, relevant, 5)
        totals["hr5"] += hit_rate_at_k(rec_5, relevant, 5)

        totals["p10"] += precision_at_k(rec_10, relevant, 10)
        totals["r10"] += recall_at_k(rec_10, relevant, 10)
        totals["ndcg10"] += ndcg_at_k(rec_10, relevant, 10)
        totals["map10"] += map_at_k(rec_10, relevant, 10)
        totals["mrr"] += mrr(rec_10, relevant)
        totals["hr10"] += hit_rate_at_k(rec_10, relevant, 10)

        cnt = len(rec_10)
        total_recs_count += cnt
        if cnt > 0:
            users_with_recs += 1
            unique_rec_items.update(rec_10)
        else:
            users_zero_recs += 1
        if cnt < 10:
            users_fewer_than_10 += 1

    return {
        "users_evaluated": n_users,
        "precision_at_5": totals["p5"] / n_users,
        "recall_at_5": totals["r5"] / n_users,
        "ndcg_at_5": totals["ndcg5"] / n_users,
        "hit_rate_at_5": totals["hr5"] / n_users,
        "precision_at_10": totals["p10"] / n_users,
        "recall_at_10": totals["r10"] / n_users,
        "ndcg_at_10": totals["ndcg10"] / n_users,
        "map_at_10": totals["map10"] / n_users,
        "mrr": totals["mrr"] / n_users,
        "hit_rate_at_10": totals["hr10"] / n_users,
        "unique_recommended_items": len(unique_rec_items),
        "catalog_coverage_full": len(unique_rec_items) / total_catalog_items,
        "catalog_coverage_train": len(unique_rec_items) / train_catalog_items,
        "recommendation_coverage": users_with_recs / n_users,
        "avg_recs_per_user": total_recs_count / n_users,
        "pct_fewer_than_10": users_fewer_than_10 / n_users,
        "users_with_zero_recs": users_zero_recs,
        "eval_latency_seconds": latency_s,
        "latency_ms_per_user": (latency_s * 1000.0) / n_users,
    }


def main() -> None:
    print("Loading train and validation splits (test untouched)...")
    train_rows = load_split(TRAIN_PATH, "train")
    val_rows = load_split(VALIDATION_PATH, "validation")
    items_df = pl.read_parquet(ITEMS_PATH, columns=["item_id"])
    total_catalog_items = items_df.height

    train_history_rows: dict[int, list[dict[str, object]]] = {}
    train_items: set[int] = set()
    for row in train_rows:
        uid = int(row["user_id"])
        train_history_rows.setdefault(uid, []).append(row)
        train_items.add(int(row["item_id"]))

    held_out_items: dict[int, set[int]] = {}
    for row in val_rows:
        uid = int(row["user_id"])
        held_out_items.setdefault(uid, set()).add(int(row["item_id"]))

    eligible_histories = {
        uid: train_history_rows[uid]
        for uid in held_out_items
        if uid in train_history_rows
    }
    print(f"Eligible warm validation users: {len(eligible_histories):,}")
    print(f"Train items: {len(train_items):,} | Full catalog: {total_catalog_items:,}")

    # Prebuild the three Gate 2 interaction matrices once.
    matrices = {
        w: build_interaction_matrix(
            pl.read_parquet(TRAIN_PATH),
            weighting=w,
        )
        for w in ("confidence_weighted", "positive_only", "binary")
    }

    records: list[dict[str, object]] = []

    # 1. Baseline comparison on the exact 6,181 validation users
    print("\nEvaluating baselines on validation...")
    item_categories = load_item_categories(ITEMS_PATH, include_other=False)

    t0 = time.perf_counter()
    pop = PopularityRecommender(decay_rate=0.001).fit(
        train_rows, item_categories=item_categories
    )
    pop_fit_s = time.perf_counter() - t0

    def pop_batch(histories: dict[int, list[dict[str, object]]], k: int) -> dict[int, list[int]]:
        return {
            uid: pop.recommend(
                user_id=uid,
                k=k,
                history=[int(r["item_id"]) for r in rows],
            )
            for uid, rows in histories.items()
        }

    pop_stats = evaluate_with_coverage(
        eligible_histories,
        held_out_items,
        pop_batch,
        total_catalog_items,
        len(train_items),
    )
    records.append({
        "model": "popularity_baseline",
        "weighting": "time_decayed_rating",
        "similarity": "n/a",
        "top_n": 0,
        "min_cooc": 0,
        "shrinkage": 0.0,
        "normalize": False,
        "fit_seconds": pop_fit_s,
        "memory_mb": 0.0,
        "retained_edges": 0,
        **pop_stats,
    })

    t0 = time.perf_counter()
    cb = ContentBasedRecommender(embeddings_path=EMBEDDINGS_PATH).fit()
    cb_fit_s = time.perf_counter() - t0
    cb_stats = evaluate_with_coverage(
        eligible_histories,
        held_out_items,
        lambda h, k: cb.recommend_batch(h, k=k, batch_size=64),
        total_catalog_items,
        len(train_items),
    )
    records.append({
        "model": "content_based_v2",
        "weighting": "recency_rating",
        "similarity": "embedding_dot",
        "top_n": 0,
        "min_cooc": 0,
        "shrinkage": 0.0,
        "normalize": False,
        "fit_seconds": cb_fit_s,
        "memory_mb": (cb.embeddings.nbytes + cb.item_ids.nbytes) / (1024 * 1024),
        "retained_edges": 0,
        **cb_stats,
    })

    hybrid = HybridRecommender(
        content_recommender=cb,
        popularity_recommender=pop,
        batch_size=64,
        item_categories=item_categories,
    )
    hybrid_stats = evaluate_with_coverage(
        eligible_histories,
        held_out_items,
        lambda h, k: hybrid.recommend_batch(h, k=k),
        total_catalog_items,
        len(train_items),
    )
    records.append({
        "model": "phase3_hybrid",
        "weighting": "recency_rating+pop",
        "similarity": "hybrid",
        "top_n": 0,
        "min_cooc": 0,
        "shrinkage": 0.0,
        "normalize": False,
        "fit_seconds": cb_fit_s + pop_fit_s,
        "memory_mb": (cb.embeddings.nbytes + cb.item_ids.nbytes) / (1024 * 1024),
        "retained_edges": 0,
        **hybrid_stats,
    })

    # 2. Controlled Item-Item CF hyperparameter sweep on validation
    experiments: list[
        tuple[WeightingStrategy, SimilarityMetric, int, int, float, bool]
    ] = [
        # Compare weightings with Cosine (top_n=50, min_cooc=1, shrink=0)
        ("confidence_weighted", "cosine", 50, 1, 0.0, False),
        ("positive_only", "cosine", 50, 1, 0.0, False),
        ("binary", "cosine", 50, 1, 0.0, False),
        # Compare similarity metrics (top_n=50, min_cooc=1)
        ("positive_only", "jaccard", 50, 1, 0.0, False),
        ("confidence_weighted", "jaccard", 50, 1, 0.0, False),
        ("confidence_weighted", "shrinkage_cooccurrence", 50, 1, 10.0, False),
        ("confidence_weighted", "shrinkage_cooccurrence", 50, 1, 50.0, False),
        # Shrinkage on Cosine (confidence_weighted, top_n=50, min_cooc=1)
        ("confidence_weighted", "cosine", 50, 1, 10.0, False),
        ("confidence_weighted", "cosine", 50, 1, 50.0, False),
        # Neighborhood size (confidence_weighted, cosine, shrink=10)
        ("confidence_weighted", "cosine", 20, 1, 10.0, False),
        ("confidence_weighted", "cosine", 100, 1, 10.0, False),
        ("confidence_weighted", "cosine", 200, 1, 10.0, False),
        # Min co-occurrence threshold (confidence_weighted, cosine, top_n=50)
        ("confidence_weighted", "cosine", 50, 2, 0.0, False),
        ("confidence_weighted", "cosine", 50, 2, 10.0, False),
        ("confidence_weighted", "cosine", 50, 3, 0.0, False),
        # Score normalization check
        ("confidence_weighted", "cosine", 50, 1, 10.0, True),
        ("confidence_weighted", "cosine", 50, 1, 0.0, True),
    ]

    print("\nRunning controlled Item-Item CF validation sweep...")
    for idx, (weighting, sim, top_n, min_cooc, shrink, norm) in enumerate(
        experiments, start=1
    ):
        model = ItemItemCFRecommender(
            similarity_metric=sim,
            top_n_neighbors=top_n,
            min_cooccurrence=min_cooc,
            shrinkage=shrink,
            normalize_scores=norm,
            batch_size=256,
        ).fit(matrices[weighting])

        stats = evaluate_with_coverage(
            eligible_histories,
            held_out_items,
            lambda h, k, m=model: m.recommend_batch(h, k=k),
            total_catalog_items,
            len(train_items),
        )

        # Cross-check one config with official evaluate_recommender for parity
        if idx == 1:
            official = evaluate_recommender(
                interactions=train_rows + val_rows,
                recommender=lambda u, hist, k: [],
                k=10,
                evaluation_split="validation",
                batch_recommender=model.recommend_batch,
            )
            assert abs(official.ndcg_at_k - float(stats["ndcg_at_10"])) < 1e-12
            assert official.users_evaluated == stats["users_evaluated"]

        records.append({
            "model": f"item_item_cf_{sim}",
            "weighting": weighting,
            "similarity": sim,
            "top_n": top_n,
            "min_cooc": min_cooc,
            "shrinkage": shrink,
            "normalize": norm,
            "fit_seconds": model.fit_duration_seconds,
            "memory_mb": model.memory_bytes / (1024 * 1024),
            "retained_edges": model.n_edges,
            **stats,
        })
        print(
            f"[{idx:2d}/{len(experiments)}] {weighting:<19} {sim:<22} "
            f"N={top_n:<3} min_c={min_cooc} sh={shrink:<4.0f} norm={norm!s:<5} | "
            f"P@10={stats['precision_at_10']:.6f} R@10={stats['recall_at_10']:.6f} "
            f"NDCG@10={stats['ndcg_at_10']:.6f} RecCov={stats['recommendation_coverage']:.2%}"
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS_DIR / "item_item_cf_metrics.csv"
    pl.DataFrame(records).write_csv(out_csv)
    print(f"\nSaved Item-Item CF validation metrics to: {out_csv}")


if __name__ == "__main__":
    main()
