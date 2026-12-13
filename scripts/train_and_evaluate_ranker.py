from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import polars as pl

from scripts.generate_candidates import DEFAULT_ITEMS_PATH, DEFAULT_TRAIN_PATH
from src.features.categories import load_item_categories
from src.ranking import (
    FEATURE_NAMES,
    HistGBDTRanker,
    HistGBDTRankerConfig,
    LogisticPointwiseRanker,
    NeuralLTRConfig,
    NeuralLTRRanker,
    Phase5FusionRanker,
    PopularityBaselineRanker,
    RankingDataset,
    WeightedLinearRanker,
    evaluate_ranker,
)
from src.ranking.config import WeightedLinearConfig
from src.recommenders.popularity import PopularityRecommender

DATASETS_DIR = Path("data/models/ranking_datasets")
MODELS_DIR = Path("data/models")
REPORTS_DIR = Path("reports/phase-6")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
TEST_PATH = Path("data/processed/test_interactions.parquet")


def _load_ground_truth(
    split_path: Path,
    warm_uids: set[int],
) -> dict[int, set[int]]:
    df = pl.read_parquet(split_path).select(["user_id", "item_id"])
    gt: dict[int, set[int]] = defaultdict(set)
    for row in df.to_dicts():
        uid = int(row["user_id"])
        if uid in warm_uids:
            gt[uid].add(int(row["item_id"]))
    return dict(gt)


def _compute_train_user_segments(
    train_path: Path,
    target_uids: set[int],
) -> dict[str, list[int]]:
    df = (
        pl.read_parquet(train_path)
        .filter(pl.col("user_id").is_in(list(target_uids)))
        .select(["user_id", "rating"])
    )
    by_user: dict[int, list[float]] = defaultdict(list)
    for row in df.to_dicts():
        by_user[int(row["user_id"])].append(
            float(row["rating"]) if row["rating"] is not None else 5.0
        )

    segments: dict[str, list[int]] = {
        "high_activity_ge5": [],
        "medium_activity_2_4": [],
        "low_activity_eq1": [],
        "negative_only": [],
    }
    for uid in sorted(target_uids):
        ratings = by_user.get(uid, [])
        if not any(r >= 3.0 for r in ratings):
            segments["negative_only"].append(uid)
        elif len(ratings) >= 5:
            segments["high_activity_ge5"].append(uid)
        elif len(ratings) >= 2:
            segments["medium_activity_2_4"].append(uid)
        else:
            segments["low_activity_eq1"].append(uid)
    return segments


def _head_popular_items(train_path: Path, item_categories: dict[int, str], top_k: int = 500) -> set[int]:
    rows = (
        pl.read_parquet(train_path)
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )
    pop = PopularityRecommender().fit(rows, item_categories=item_categories)
    return set(pop.recommend(user_id=0, k=top_k))


def run_training_and_evaluation() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Phase 6 ranking datasets...", flush=True)
    train_ds = RankingDataset.load(DATASETS_DIR / "train")
    val_ds = RankingDataset.load(DATASETS_DIR / "validation")
    test_ds = RankingDataset.load(DATASETS_DIR / "test")

    val_uids = [int(u) for u in val_ds.user_ids.tolist()]
    test_uids = [int(u) for u in test_ds.user_ids.tolist()]
    val_gt = _load_ground_truth(VALIDATION_PATH, set(val_uids))
    test_gt = _load_ground_truth(TEST_PATH, set(test_uids))

    item_categories = load_item_categories(DEFAULT_ITEMS_PATH)
    total_catalog = len(pl.read_parquet(DEFAULT_ITEMS_PATH).select(["item_id"]))
    head_500 = _head_popular_items(DEFAULT_TRAIN_PATH, item_categories, top_k=500)

    # 1. Baseline Rankers
    fusion_ranker = Phase5FusionRanker().fit(train_ds)
    pop_ranker = PopularityBaselineRanker().fit(train_ds)
    weighted_ranker = WeightedLinearRanker(WeightedLinearConfig()).fit(train_ds)
    logistic_ranker = LogisticPointwiseRanker(c_reg=0.5, random_state=42).fit(train_ds)
    logistic_ranker.save(MODELS_DIR / "ranker_logistic")

    # 2. Controlled Hyperparameter Tuning strictly on Validation
    tuning_rows: list[dict[str, object]] = []

    gbdt_trials = [
        ("gbdt_d4_lr05_l20", HistGBDTRankerConfig(max_iter=200, learning_rate=0.05, max_depth=4, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=42)),
        ("gbdt_d6_lr05_l30", HistGBDTRankerConfig(max_iter=250, learning_rate=0.05, max_depth=6, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, random_state=42)),
        ("gbdt_d4_lr03_l50", HistGBDTRankerConfig(max_iter=300, learning_rate=0.03, max_depth=4, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=5.0, random_state=42)),
        ("gbdt_d6_lr03_l50_reg5", HistGBDTRankerConfig(max_iter=300, learning_rate=0.03, max_depth=6, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=5.0, random_state=42)),
    ]

    best_gbdt: HistGBDTRanker | None = None
    best_gbdt_ndcg = -1.0
    best_gbdt_cfg_name = ""

    for trial_name, cfg in gbdt_trials:
        model = HistGBDTRanker(cfg, name=trial_name).fit(train_ds, val_ds)
        metrics = evaluate_ranker(
            model,
            val_ds,
            val_gt,
            item_categories=item_categories,
            head_popular_items=head_500,
            total_catalog_items=total_catalog,
            eval_user_ids=val_uids,
        )
        row = {
            "trial_id": trial_name,
            "model_family": "HistGBDT",
            "params": json.dumps(
                {
                    "max_depth": cfg.max_depth,
                    "learning_rate": cfg.learning_rate,
                    "min_samples_leaf": cfg.min_samples_leaf,
                    "l2_regularization": cfg.l2_regularization,
                    "max_iter": cfg.max_iter,
                }
            ),
            "fit_seconds": model.fit_duration_seconds,
            "val_ndcg_at_5": metrics["ndcg_at_5"],
            "val_ndcg_at_10": metrics["ndcg_at_10"],
            "val_ndcg_at_20": metrics["ndcg_at_20"],
            "val_map_at_10": metrics["map_at_10"],
            "val_mrr_at_10": metrics["mrr_at_10"],
            "val_recall_at_10": metrics["recall_at_10"],
        }
        tuning_rows.append(row)
        print(
            f"  [Tune {trial_name}] val NDCG@10={metrics['ndcg_at_10']:.6f}, MAP@10={metrics['map_at_10']:.6f} ({model.fit_duration_seconds:.2f}s)",
            flush=True,
        )
        if float(metrics["ndcg_at_10"]) > best_gbdt_ndcg:
            best_gbdt_ndcg = float(metrics["ndcg_at_10"])
            best_gbdt = model
            best_gbdt_cfg_name = trial_name

    assert best_gbdt is not None
    best_gbdt.name = "hist_gbdt_ltr"
    best_gbdt.save(MODELS_DIR / "ranker_hist_gbdt")

    neural_trials = [
        ("neural_pairwise_64_32_lr1e3", NeuralLTRConfig(hidden_dims=(64, 32), dropout=0.15, learning_rate=1e-3, weight_decay=1e-4, epochs=25, loss_type="pairwise_ndcg", random_state=42)),
        ("neural_pairwise_128_64_lr5e4", NeuralLTRConfig(hidden_dims=(128, 64), dropout=0.20, learning_rate=5e-4, weight_decay=5e-4, epochs=25, loss_type="pairwise_ndcg", random_state=42)),
        ("neural_listnet_64_32_lr1e3", NeuralLTRConfig(hidden_dims=(64, 32), dropout=0.15, learning_rate=1e-3, weight_decay=1e-4, epochs=25, loss_type="listnet", random_state=42)),
        ("neural_listnet_128_64_lr5e4", NeuralLTRConfig(hidden_dims=(128, 64), dropout=0.20, learning_rate=5e-4, weight_decay=5e-4, epochs=25, loss_type="listnet", random_state=42)),
    ]

    best_neural: NeuralLTRRanker | None = None
    best_neural_ndcg = -1.0
    best_neural_cfg_name = ""

    for trial_name, cfg in neural_trials:
        model = NeuralLTRRanker(cfg, name=trial_name).fit(train_ds, val_ds)
        metrics = evaluate_ranker(
            model,
            val_ds,
            val_gt,
            item_categories=item_categories,
            head_popular_items=head_500,
            total_catalog_items=total_catalog,
            eval_user_ids=val_uids,
        )
        row = {
            "trial_id": trial_name,
            "model_family": "NeuralLTR",
            "params": json.dumps(
                {
                    "loss_type": cfg.loss_type,
                    "hidden_dims": cfg.hidden_dims,
                    "learning_rate": cfg.learning_rate,
                    "dropout": cfg.dropout,
                    "best_epoch": model.best_epoch,
                }
            ),
            "fit_seconds": model.fit_duration_seconds,
            "val_ndcg_at_5": metrics["ndcg_at_5"],
            "val_ndcg_at_10": metrics["ndcg_at_10"],
            "val_ndcg_at_20": metrics["ndcg_at_20"],
            "val_map_at_10": metrics["map_at_10"],
            "val_mrr_at_10": metrics["mrr_at_10"],
            "val_recall_at_10": metrics["recall_at_10"],
        }
        tuning_rows.append(row)
        print(
            f"  [Tune {trial_name}] val NDCG@10={metrics['ndcg_at_10']:.6f}, best_ep={model.best_epoch} ({model.fit_duration_seconds:.2f}s)",
            flush=True,
        )
        if float(metrics["ndcg_at_10"]) > best_neural_ndcg:
            best_neural_ndcg = float(metrics["ndcg_at_10"])
            best_neural = model
            best_neural_cfg_name = trial_name

    assert best_neural is not None
    best_neural.name = "neural_ltr"
    best_neural.save(MODELS_DIR / "ranker_neural_ltr")
    pl.DataFrame(tuning_rows).write_csv(REPORTS_DIR / "tuning_results.csv")

    # Select winning overall ML ranker purely on validation NDCG@10
    winner = best_neural if best_neural_ndcg >= best_gbdt_ndcg else best_gbdt
    winner_cfg_name = best_neural_cfg_name if best_neural_ndcg >= best_gbdt_ndcg else best_gbdt_cfg_name
    winner.save(MODELS_DIR / "best_ranker")
    print(f"Selected winning ML ranker on validation: {winner.name} ({winner_cfg_name})", flush=True)

    # 3. Complete Validation & Untouched Test Comparison
    all_models = [
        fusion_ranker,
        pop_ranker,
        weighted_ranker,
        logistic_ranker,
        best_gbdt,
        best_neural,
    ]
    val_rows = [
        evaluate_ranker(
            m,
            val_ds,
            val_gt,
            item_categories=item_categories,
            head_popular_items=head_500,
            total_catalog_items=total_catalog,
            eval_user_ids=val_uids,
        )
        for m in all_models
    ]
    pl.DataFrame(val_rows).write_csv(REPORTS_DIR / "validation_model_comparison.csv")

    test_rows = [
        evaluate_ranker(
            m,
            test_ds,
            test_gt,
            item_categories=item_categories,
            head_popular_items=head_500,
            total_catalog_items=total_catalog,
            eval_user_ids=test_uids,
        )
        for m in all_models
    ]
    pl.DataFrame(test_rows).write_csv(REPORTS_DIR / "test_model_comparison.csv")

    # 4. Feature Importance Analysis
    log_imp = logistic_ranker.feature_importances(val_ds) or {}
    gbdt_imp = best_gbdt.feature_importances(val_ds) or {}
    neural_imp = best_neural.feature_importances(val_ds) or {}
    imp_rows = [
        {
            "feature": fname,
            "logistic_abs_coef": log_imp.get(fname, 0.0),
            "gbdt_perm_importance_auc": gbdt_imp.get(fname, 0.0),
            "neural_grad_saliency": neural_imp.get(fname, 0.0),
        }
        for fname in FEATURE_NAMES
    ]
    pl.DataFrame(imp_rows).write_csv(REPORTS_DIR / "feature_importance.csv")

    # 5. User Activity Segment Evaluation (Validation & Test)
    seg_rows: list[dict[str, object]] = []
    for split_name, ds, gt, uids_all in (
        ("validation", val_ds, val_gt, val_uids),
        ("test", test_ds, test_gt, test_uids),
    ):
        segs = _compute_train_user_segments(DEFAULT_TRAIN_PATH, set(uids_all))
        for seg_name, seg_uids in segs.items():
            for m in (fusion_ranker, best_gbdt, best_neural):
                res = evaluate_ranker(
                    m,
                    ds,
                    gt,
                    item_categories=item_categories,
                    head_popular_items=head_500,
                    total_catalog_items=total_catalog,
                    eval_user_ids=seg_uids,
                )
                res["split"] = split_name
                res["segment"] = seg_name
                seg_rows.append(res)
    pl.DataFrame(seg_rows).write_csv(REPORTS_DIR / "segment_evaluation.csv")

    summary = {
        "total_duration_seconds": round(time.perf_counter() - t0, 2),
        "best_gbdt_trial": best_gbdt_cfg_name,
        "best_gbdt_val_ndcg10": best_gbdt_ndcg,
        "best_neural_trial": best_neural_cfg_name,
        "best_neural_val_ndcg10": best_neural_ndcg,
        "winning_ranker": winner.name,
    }
    (REPORTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Completed Phase 6 training & evaluation in {summary['total_duration_seconds']}s.", flush=True)


if __name__ == "__main__":
    run_training_and_evaluation()
