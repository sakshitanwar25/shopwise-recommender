from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.evaluation.metrics import (
    hit_rate_at_k,
    map_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.ranking.feature_schema import FEATURE_INDEX
from src.ranking.ranker import BaseRanker
from src.ranking.training_data import RankingDataset


def rank_dataset_predictions(
    ranker: BaseRanker,
    dataset: RankingDataset,
    *,
    k: int = 20,
) -> tuple[dict[int, list[int]], float]:
    """Score a grouped RankingDataset and return Top-K ordered item IDs per user."""
    if k <= 0:
        raise ValueError("k must be > 0")
    if dataset.n_rows == 0 or dataset.n_groups == 0:
        return {}, 0.0

    t0 = time.perf_counter()
    preds = ranker.predict(dataset.X, groups=dataset.groups)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    ranked_by_user: dict[int, list[int]] = {}
    for uid, start, end in dataset.group_slices():
        grp_scores = np.nan_to_num(
            preds[start:end].astype(np.float64, copy=False),
            nan=-1e12,
            posinf=1e12,
            neginf=-1e12,
        )
        grp_ids = dataset.item_ids[start:end]
        order = np.lexsort((grp_ids, -grp_scores))
        ranked_by_user[uid] = [int(grp_ids[pos]) for pos in order[:k]]

    return ranked_by_user, latency_ms


def evaluate_ranker(
    ranker: BaseRanker,
    dataset: RankingDataset,
    held_out_items: Mapping[int, set[int]],
    *,
    item_categories: Mapping[int, str] | None = None,
    head_popular_items: set[int] | None = None,
    total_catalog_items: int = 0,
    eval_user_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate a ranker on identical user groups & held-out ground truth."""
    ranked_20, predict_ms = rank_dataset_predictions(ranker, dataset, k=20)
    slices_map = {uid: (s, e) for uid, s, e in dataset.group_slices()}

    # Use explicit eval_user_ids (all eligible split users) when provided, else dataset groups
    target_uids = (
        [int(uid) for uid in eval_user_ids]
        if eval_user_ids is not None
        else [int(uid) for uid in dataset.user_ids.tolist()]
    )
    n_users = len(target_uids)
    if n_users == 0:
        return {"model": ranker.name, "users_evaluated": 0}

    sums = {
        "p5": 0.0,
        "r5": 0.0,
        "ndcg5": 0.0,
        "hr5": 0.0,
        "p10": 0.0,
        "r10": 0.0,
        "ndcg10": 0.0,
        "map10": 0.0,
        "mrr10": 0.0,
        "hr10": 0.0,
        "p20": 0.0,
        "r20": 0.0,
        "ndcg20": 0.0,
        "hr20": 0.0,
        "pool_recall": 0.0,
        "pool_hr": 0.0,
    }
    pool_hits_total = 0
    total_rel_items = 0
    unique_top10: set[int] = set()
    distinct_cats_sum = 0
    pop_score_sum = 0.0
    pop_count = 0
    long_tail_count = 0
    top10_total = 0

    idx_item_pop = FEATURE_INDEX["item_train_popularity_score"]
    item_pop_col = dataset.X[:, idx_item_pop] if dataset.n_rows > 0 else np.empty(0)

    for uid in target_uids:
        relevant = held_out_items.get(uid, set())
        total_rel_items += len(relevant)
        recs20 = ranked_20.get(uid, [])
        recs10 = recs20[:10]
        recs5 = recs20[:5]

        sums["p5"] += precision_at_k(recs5, relevant, 5)
        sums["r5"] += recall_at_k(recs5, relevant, 5)
        sums["ndcg5"] += ndcg_at_k(recs5, relevant, 5)
        sums["hr5"] += hit_rate_at_k(recs5, relevant, 5)

        sums["p10"] += precision_at_k(recs10, relevant, 10)
        sums["r10"] += recall_at_k(recs10, relevant, 10)
        sums["ndcg10"] += ndcg_at_k(recs10, relevant, 10)
        sums["map10"] += map_at_k(recs10, relevant, 10)
        sums["mrr10"] += mrr(recs10, relevant)
        sums["hr10"] += hit_rate_at_k(recs10, relevant, 10)

        sums["p20"] += precision_at_k(recs20, relevant, 20)
        sums["r20"] += recall_at_k(recs20, relevant, 20)
        sums["ndcg20"] += ndcg_at_k(recs20, relevant, 20)
        sums["hr20"] += hit_rate_at_k(recs20, relevant, 20)

        if uid in slices_map:
            s, e = slices_map[uid]
            pool_ids = dataset.item_ids[s:e]
            pool_set = {int(iid) for iid in pool_ids.tolist()}
            hits = len(pool_set & relevant)
            pool_hits_total += hits
            if relevant:
                sums["pool_recall"] += hits / len(relevant)
                sums["pool_hr"] += 1.0 if hits > 0 else 0.0

            if recs10:
                pop_lookup = {
                    int(iid): float(item_pop_col[s + pos])
                    for pos, iid in enumerate(pool_ids.tolist())
                }
                for iid in recs10:
                    pop_score_sum += pop_lookup.get(iid, 0.0)
                    pop_count += 1

        unique_top10.update(recs10)
        top10_total += len(recs10)
        if head_popular_items is not None:
            long_tail_count += sum(1 for iid in recs10 if iid not in head_popular_items)
        if item_categories is not None:
            cats = {item_categories.get(iid, "Other") for iid in recs10}
            distinct_cats_sum += len(cats)

    cat_cov = (
        (100.0 * len(unique_top10) / total_catalog_items)
        if total_catalog_items > 0
        else 0.0
    )

    return {
        "model": ranker.name,
        "users_evaluated": n_users,
        "candidate_recall_upper_bound": sums["pool_recall"] / n_users,
        "candidate_hit_rate_upper_bound": sums["pool_hr"] / n_users,
        "candidate_pool_hits": pool_hits_total,
        "total_relevant_items": total_rel_items,
        "ndcg_at_5": sums["ndcg5"] / n_users,
        "ndcg_at_10": sums["ndcg10"] / n_users,
        "ndcg_at_20": sums["ndcg20"] / n_users,
        "precision_at_5": sums["p5"] / n_users,
        "precision_at_10": sums["p10"] / n_users,
        "precision_at_20": sums["p20"] / n_users,
        "recall_at_5": sums["r5"] / n_users,
        "recall_at_10": sums["r10"] / n_users,
        "recall_at_20": sums["r20"] / n_users,
        "map_at_10": sums["map10"] / n_users,
        "mrr_at_10": sums["mrr10"] / n_users,
        "hit_rate_at_5": sums["hr5"] / n_users,
        "hit_rate_at_10": sums["hr10"] / n_users,
        "hit_rate_at_20": sums["hr20"] / n_users,
        "unique_items_top10": len(unique_top10),
        "catalog_coverage_at_10_pct": cat_cov,
        "avg_distinct_categories_at_10": distinct_cats_sum / n_users,
        "mean_item_train_pop_top10": (pop_score_sum / pop_count) if pop_count else 0.0,
        "long_tail_share_pct": (
            (100.0 * long_tail_count / top10_total) if top10_total and head_popular_items is not None else 0.0
        ),
        "rank_predict_total_ms": predict_ms,
        "rank_predict_ms_per_user": predict_ms / n_users,
    }
