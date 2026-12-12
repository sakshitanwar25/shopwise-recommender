from __future__ import annotations

import time
import tracemalloc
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
from src.features.interaction_matrix import (
    InteractionMatrixData,
    WeightingStrategy,
    build_interaction_matrix,
)
from src.recommenders.implicit_mf import ImplicitMFRecommender

DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports/phase-4")

TRAIN_PATH = DATA_DIR / "train_interactions.parquet"
VALIDATION_PATH = DATA_DIR / "validation_interactions.parquet"
ITEMS_PATH = DATA_DIR / "enriched_items.parquet"


def evaluate_predictions(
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


def run_als_trial(
    stage: str,
    data: InteractionMatrixData,
    eligible_histories: dict[int, list[dict[str, object]]],
    held_out_items: dict[int, set[int]],
    total_catalog_items: int,
    train_catalog_items: int,
    factors: int,
    regularization: float,
    alpha: float,
    iterations: int,
    scheme: WeightingStrategy,
    verify_rows: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    tracemalloc.start()
    model = ImplicitMFRecommender(
        factors=factors,
        regularization=regularization,
        alpha=alpha,
        iterations=iterations,
        random_state=42,
        confidence_scheme=scheme,
        batch_size=256,
    ).fit(data, compute_loss=True)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = evaluate_predictions(
        eligible_histories,
        held_out_items,
        lambda h, k: model.recommend_batch(h, k=k),
        total_catalog_items,
        train_catalog_items,
    )

    if verify_rows is not None:
        official = evaluate_recommender(
            interactions=verify_rows,
            recommender=lambda u, hist, k: [],
            k=10,
            evaluation_split="validation",
            batch_recommender=model.recommend_batch,
        )
        assert abs(official.ndcg_at_k - float(stats["ndcg_at_10"])) < 1e-12
        assert official.users_evaluated == stats["users_evaluated"]

    record: dict[str, object] = {
        "stage": stage,
        "scheme": scheme,
        "factors": factors,
        "regularization": regularization,
        "alpha": alpha,
        "iterations": iterations,
        "fit_seconds": model.fit_duration_seconds,
        "initial_objective": model.objective_history[0],
        "final_objective": model.objective_history[-1],
        "memory_mb": model.memory_bytes / (1024 * 1024),
        "peak_traced_mb": peak_mem / (1024 * 1024),
        "active_users": model.n_active_users,
        "active_items": model.n_active_items,
        **stats,
    }
    print(
        f"[{stage:<12}] scheme={scheme:<19} f={factors:<2} reg={regularization:<4} "
        f"alpha={alpha:<4.0f} it={iterations:<2} | fit={model.fit_duration_seconds:5.1f}s | "
        f"P@10={stats['precision_at_10']:.6f} R@10={stats['recall_at_10']:.6f} "
        f"NDCG@10={stats['ndcg_at_10']:.6f} Cov={stats['recommendation_coverage']:.2%}"
    )
    return record


def main() -> None:
    print("Loading train and validation splits (test untouched)...")
    train_df = pl.read_parquet(TRAIN_PATH)
    val_df = pl.read_parquet(VALIDATION_PATH)
    total_catalog_items = pl.read_parquet(ITEMS_PATH, columns=["item_id"]).height

    train_rows = (
        train_df.with_columns(pl.lit("train").alias("split"))
        .select(["user_id", "item_id", "event_type", "rating", "event_ts", "split"])
        .to_dicts()
    )
    val_rows = (
        val_df.with_columns(pl.lit("validation").alias("split"))
        .select(["user_id", "item_id", "event_type", "rating", "event_ts", "split"])
        .to_dicts()
    )

    train_history_rows: dict[int, list[dict[str, object]]] = {}
    train_items: set[int] = set()
    for row in train_rows:
        uid = int(row["user_id"])
        train_history_rows.setdefault(uid, []).append(row)
        train_items.add(int(row["item_id"]))

    held_out_items: dict[int, set[int]] = {}
    for row in val_rows:
        held_out_items.setdefault(int(row["user_id"]), set()).add(int(row["item_id"]))

    eligible_histories = {
        uid: train_history_rows[uid]
        for uid in held_out_items
        if uid in train_history_rows
    }
    print(f"Eligible warm validation users: {len(eligible_histories):,}")

    cw_data = InteractionMatrixData.load(Path("data/models/interaction_matrix"))
    pos_data = build_interaction_matrix(train_df, weighting="positive_only")

    results: list[dict[str, object]] = []

    # Stage 1: Latent factors (reg=0.1, alpha=40, iters=10)
    for f in (16, 32, 64):
        results.append(
            run_als_trial(
                "factors",
                cw_data,
                eligible_histories,
                held_out_items,
                total_catalog_items,
                len(train_items),
                factors=f,
                regularization=0.1,
                alpha=40.0,
                iterations=10,
                scheme="confidence_weighted",
                verify_rows=(train_rows + val_rows) if f == 32 else None,
            )
        )

    best_factor_row = max(
        [r for r in results if r["stage"] == "factors"],
        key=lambda r: (float(r["ndcg_at_10"]), float(r["recall_at_10"])),
    )
    best_f = int(best_factor_row["factors"])

    # Stage 2: Regularization at best_f (alpha=40, iters=10)
    for reg in (0.01, 1.0):
        results.append(
            run_als_trial(
                "reg",
                cw_data,
                eligible_histories,
                held_out_items,
                total_catalog_items,
                len(train_items),
                factors=best_f,
                regularization=reg,
                alpha=40.0,
                iterations=10,
                scheme="confidence_weighted",
            )
        )

    best_reg_row = max(
        [
            r
            for r in results
            if r["factors"] == best_f and r["alpha"] == 40.0 and r["iterations"] == 10
        ],
        key=lambda r: (float(r["ndcg_at_10"]), float(r["recall_at_10"])),
    )
    best_reg = float(best_reg_row["regularization"])

    # Stage 3: Confidence scaling alpha at (best_f, best_reg, iters=10)
    for alpha in (10.0, 20.0):
        results.append(
            run_als_trial(
                "alpha",
                cw_data,
                eligible_histories,
                held_out_items,
                total_catalog_items,
                len(train_items),
                factors=best_f,
                regularization=best_reg,
                alpha=alpha,
                iterations=10,
                scheme="confidence_weighted",
            )
        )

    best_alpha_row = max(
        [
            r
            for r in results
            if r["factors"] == best_f
            and r["regularization"] == best_reg
            and r["iterations"] == 10
        ],
        key=lambda r: (float(r["ndcg_at_10"]), float(r["recall_at_10"])),
    )
    best_alpha = float(best_alpha_row["alpha"])

    # Stage 4: Iterations at (best_f, best_reg, best_alpha)
    for iters in (5, 15):
        results.append(
            run_als_trial(
                "iterations",
                cw_data,
                eligible_histories,
                held_out_items,
                total_catalog_items,
                len(train_items),
                factors=best_f,
                regularization=best_reg,
                alpha=best_alpha,
                iterations=iters,
                scheme="confidence_weighted",
            )
        )

    best_iter_row = max(
        [
            r
            for r in results
            if r["factors"] == best_f
            and r["regularization"] == best_reg
            and r["alpha"] == best_alpha
            and r["scheme"] == "confidence_weighted"
        ],
        key=lambda r: (float(r["ndcg_at_10"]), float(r["recall_at_10"])),
    )
    best_iters = int(best_iter_row["iterations"])

    # Stage 5: Compare positive_only vs confidence_weighted at selected params
    results.append(
        run_als_trial(
            "scheme",
            pos_data,
            eligible_histories,
            held_out_items,
            total_catalog_items,
            len(train_items),
            factors=best_f,
            regularization=best_reg,
            alpha=best_alpha,
            iterations=best_iters,
            scheme="positive_only",
        )
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS_DIR / "als_tuning_metrics.csv"
    pl.DataFrame(results).write_csv(out_csv)
    print(f"\nSaved ALS validation tuning results to: {out_csv}")
    print(
        f"Selected config: factors={best_f}, reg={best_reg}, "
        f"alpha={best_alpha}, iterations={best_iters}"
    )


if __name__ == "__main__":
    main()
