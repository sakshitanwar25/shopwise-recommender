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
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.hybrid import HybridRecommender
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("data/models")
REPORTS_DIR = Path("reports/phase-4")

TRAIN_PATH = DATA_DIR / "train_interactions.parquet"
VALIDATION_PATH = DATA_DIR / "validation_interactions.parquet"
TEST_PATH = DATA_DIR / "test_interactions.parquet"
ITEMS_PATH = DATA_DIR / "enriched_items.parquet"
EMBEDDINGS_PATH = DATA_DIR / "item_embeddings_v2.parquet"


def load_split(path: Path, split_name: str) -> list[dict[str, object]]:
    return (
        pl.read_parquet(path)
        .with_columns(pl.lit(split_name).alias("split"))
        .select(["user_id", "item_id", "event_type", "rating", "event_ts", "split"])
        .to_dicts()
    )


def evaluate_split_predictions(
    split_name: str,
    model_name: str,
    eligible_histories: dict[int, list[dict[str, object]]],
    held_out_items: dict[int, set[int]],
    total_split_users: int,
    batch_fn,
    total_catalog_items: int,
    train_catalog_items: int,
    fit_seconds: float,
    memory_mb: float,
) -> dict[str, object]:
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
        "model": model_name,
        "split": split_name,
        "total_split_users": total_split_users,
        "users_evaluated": n_users,
        "cold_start_users_excluded": total_split_users - n_users,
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
        "fit_seconds": fit_seconds,
        "eval_latency_seconds": latency_s,
        "latency_ms_per_user": (latency_s * 1000.0) / n_users,
        "memory_mb": memory_mb,
    }


def main() -> None:
    print("Loading temporal splits...")
    train_rows = load_split(TRAIN_PATH, "train")
    val_rows = load_split(VALIDATION_PATH, "validation")
    test_rows = load_split(TEST_PATH, "test")

    total_catalog_items = pl.read_parquet(ITEMS_PATH, columns=["item_id"]).height
    item_categories = load_item_categories(ITEMS_PATH, include_other=False)

    train_history_rows: dict[int, list[dict[str, object]]] = {}
    train_items: set[int] = set()
    for row in train_rows:
        uid = int(row["user_id"])
        train_history_rows.setdefault(uid, []).append(row)
        train_items.add(int(row["item_id"]))

    print("Loading/fitting Phase 2-4 models on training split only...")
    t0 = time.perf_counter()
    pop = PopularityRecommender(decay_rate=0.001).fit(
        train_rows, item_categories=item_categories
    )
    pop_fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    cb = ContentBasedRecommender(embeddings_path=EMBEDDINGS_PATH).fit()
    cb_fit_s = time.perf_counter() - t0
    cb_mem_mb = (cb.embeddings.nbytes + cb.item_ids.nbytes) / (1024 * 1024)

    hybrid = HybridRecommender(
        content_recommender=cb,
        popularity_recommender=pop,
        batch_size=64,
        item_categories=item_categories,
    )

    iicf = ItemItemCFRecommender.load(MODELS_DIR / "item_item_cf")
    als = ImplicitMFRecommender.load(MODELS_DIR / "implicit_als")
    als_pop = ImplicitMFRecommender.load(
        MODELS_DIR / "implicit_als",
        fallback_recommender=pop,
    )

    def pop_batch(histories: dict[int, list[dict[str, object]]], k: int) -> dict[int, list[int]]:
        return {
            uid: pop.recommend(
                user_id=uid,
                k=k,
                history=[int(r["item_id"]) for r in rows],
            )
            for uid, rows in histories.items()
        }

    models: list[tuple[str, object, float, float, object | None]] = [
        ("popularity_baseline", pop_batch, pop_fit_s, 0.0, None),
        (
            "content_based_v2",
            lambda h, k: cb.recommend_batch(h, k=k, batch_size=64),
            cb_fit_s,
            cb_mem_mb,
            None,
        ),
        (
            "phase3_hybrid",
            lambda h, k: hybrid.recommend_batch(h, k=k),
            cb_fit_s + pop_fit_s,
            cb_mem_mb,
            None,
        ),
        (
            "item_item_cf",
            lambda h, k: iicf.recommend_batch(h, k=k),
            iicf.fit_duration_seconds,
            iicf.memory_bytes / (1024 * 1024),
            iicf.recommend_batch,
        ),
        (
            "implicit_als",
            lambda h, k: als.recommend_batch(h, k=k),
            als.fit_duration_seconds,
            als.memory_bytes / (1024 * 1024),
            als.recommend_batch,
        ),
        (
            "implicit_als_with_pop_fallback",
            lambda h, k: als_pop.recommend_batch(h, k=k),
            als_pop.fit_duration_seconds + pop_fit_s,
            als_pop.memory_bytes / (1024 * 1024),
            als_pop.recommend_batch,
        ),
    ]

    all_records: list[dict[str, object]] = []
    all_interactions = train_rows + val_rows + test_rows

    for split_name, split_rows in (("validation", val_rows), ("test", test_rows)):
        held_out_items: dict[int, set[int]] = {}
        split_users: set[int] = set()
        for row in split_rows:
            uid = int(row["user_id"])
            split_users.add(uid)
            held_out_items.setdefault(uid, set()).add(int(row["item_id"]))

        eligible_histories = {
            uid: train_history_rows[uid]
            for uid in held_out_items
            if uid in train_history_rows
        }
        positive_eligible = sum(
            1
            for rows in eligible_histories.values()
            if any(
                r["rating"] is None or float(r["rating"]) >= 3.0
                for r in rows
            )
        )
        print(
            f"\n=== {split_name.upper()} SPLIT === "
            f"total_users={len(split_users):,}, warm_evaluated={len(eligible_histories):,}, "
            f"excluded_cold_start={len(split_users) - len(eligible_histories):,}, "
            f"positive_history_users={positive_eligible:,}, "
            f"negative_only_users={len(eligible_histories) - positive_eligible:,}"
        )

        for model_name, batch_fn, fit_s, mem_mb, official_batch in models:
            rec = evaluate_split_predictions(
                split_name=split_name,
                model_name=model_name,
                eligible_histories=eligible_histories,
                held_out_items=held_out_items,
                total_split_users=len(split_users),
                batch_fn=batch_fn,
                total_catalog_items=total_catalog_items,
                train_catalog_items=len(train_items),
                fit_seconds=fit_s,
                memory_mb=mem_mb,
            )

            # Cross-check with official evaluate_recommender for CF models
            if official_batch is not None:
                official = evaluate_recommender(
                    interactions=all_interactions,
                    recommender=lambda u, hist, k: [],
                    k=10,
                    evaluation_split=split_name,
                    batch_recommender=official_batch,
                )
                assert abs(official.ndcg_at_k - float(rec["ndcg_at_10"])) < 1e-12
                assert official.users_evaluated == rec["users_evaluated"]

            all_records.append(rec)
            print(
                f"  {model_name:<30} | "
                f"P@5={rec['precision_at_5']:.6f} P@10={rec['precision_at_10']:.6f} "
                f"R@10={rec['recall_at_10']:.6f} NDCG@10={rec['ndcg_at_10']:.6f} "
                f"MAP@10={rec['map_at_10']:.6f} MRR={rec['mrr']:.6f} "
                f"Cov={rec['recommendation_coverage']:.2%} CatCov={rec['catalog_coverage_full']:.2%}"
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS_DIR / "collaborative_filtering_metrics.csv"
    pl.DataFrame(all_records).write_csv(out_csv)
    print(f"\nSaved unified Phase 4 evaluation metrics to: {out_csv}")


if __name__ == "__main__":
    main()
