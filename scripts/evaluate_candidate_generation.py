from __future__ import annotations

import gc
import itertools
import time
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

from scripts.generate_candidates import (
    DEFAULT_ALS_DIR,
    DEFAULT_EMBEDDINGS_PATH,
    DEFAULT_IICF_DIR,
    DEFAULT_ITEMS_PATH,
    DEFAULT_TRAIN_PATH,
    load_item_metadata,
    load_train_rows,
)
from src.candidate_generation import (
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
    SourceCandidate,
    merge_candidates,
)
from src.evaluation.metrics import (
    hit_rate_at_k,
    map_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.recommenders.popularity import PopularityRecommender

VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
REPORTS_DIR = Path("reports/phase-5")
POOL_SIZES: tuple[int, ...] = (50, 100, 200, 500)
SOURCES: tuple[str, ...] = (
    "popularity",
    "content_based",
    "item_item_cf",
    "implicit_als",
)


def load_validation_rows(path: Path = VALIDATION_PATH) -> list[dict[str, object]]:
    return (
        pl.read_parquet(path)
        .select(["user_id", "item_id", "event_type", "rating", "event_ts"])
        .to_dicts()
    )


def build_user_splits(
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
) -> tuple[
    dict[int, list[dict[str, object]]],
    dict[int, set[int]],
    dict[int, set[int]],
    dict[int, set[int]],
]:
    val_items_by_user: dict[int, set[int]] = defaultdict(set)
    for row in val_rows:
        val_items_by_user[int(row["user_id"])].add(int(row["item_id"]))

    # Filter train history strictly to validation-active users to keep memory minimal.
    warm_histories: dict[int, list[dict[str, object]]] = defaultdict(list)
    seen_by_user: dict[int, set[int]] = defaultdict(set)
    for row in train_rows:
        uid = int(row["user_id"])
        if uid in val_items_by_user:
            warm_histories[uid].append(row)
            seen_by_user[uid].add(int(row["item_id"]))

    warm_histories_dict = dict(warm_histories)
    warm_ground_truth = {
        uid: val_items_by_user[uid]
        for uid in warm_histories_dict
    }
    cold_ground_truth = {
        uid: items
        for uid, items in val_items_by_user.items()
        if uid not in warm_histories_dict
    }
    return warm_histories_dict, dict(seen_by_user), warm_ground_truth, cold_ground_truth


def score_candidate_lists(
    *,
    label: str,
    pool_k: int,
    predictions: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    item_categories: dict[int, str],
    total_catalog_items: int,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    n_users = len(ground_truth)
    p10_sum = 0.0
    r10_sum = 0.0
    ndcg10_sum = 0.0
    map10_sum = 0.0
    mrr_sum = 0.0
    hr10_sum = 0.0

    pool_recall_sum = 0.0
    pool_hr_sum = 0.0
    pool_prec_sum = 0.0
    micro_hits = 0
    micro_total_rel = 0

    unique_items: set[int] = set()
    total_cands = 0
    users_with_cands = 0
    users_fewer_than_k = 0
    distinct_cats_sum = 0

    for uid, relevant in ground_truth.items():
        items = predictions.get(uid, [])[:pool_k]
        top10 = items[:10]

        p10_sum += precision_at_k(top10, relevant, 10)
        r10_sum += recall_at_k(top10, relevant, 10)
        ndcg10_sum += ndcg_at_k(top10, relevant, 10)
        map10_sum += map_at_k(top10, relevant, 10)
        mrr_sum += mrr(top10, relevant)
        hr10_sum += hit_rate_at_k(top10, relevant, 10)

        pool_recall_sum += recall_at_k(items, relevant, pool_k)
        pool_hr_sum += hit_rate_at_k(items, relevant, pool_k)
        pool_prec_sum += precision_at_k(items, relevant, pool_k)

        hits = len(set(items) & relevant)
        micro_hits += hits
        micro_total_rel += len(relevant)

        cnt = len(items)
        total_cands += cnt
        if cnt > 0:
            users_with_cands += 1
            unique_items.update(items)
        if cnt < pool_k:
            users_fewer_than_k += 1

        cats = {item_categories.get(iid, "Other") for iid in items}
        distinct_cats_sum += len(cats)

    row: dict[str, object] = {
        "model_or_strategy": label,
        "pool_k": pool_k,
        "users_evaluated": n_users,
        "candidate_recall_at_k": pool_recall_sum / n_users if n_users else 0.0,
        "micro_candidate_recall_at_k": (
            micro_hits / micro_total_rel if micro_total_rel else 0.0
        ),
        "hit_rate_at_k": pool_hr_sum / n_users if n_users else 0.0,
        "precision_at_k": pool_prec_sum / n_users if n_users else 0.0,
        "precision_at_10": p10_sum / n_users if n_users else 0.0,
        "recall_at_10": r10_sum / n_users if n_users else 0.0,
        "ndcg_at_10": ndcg10_sum / n_users if n_users else 0.0,
        "map_at_10": map10_sum / n_users if n_users else 0.0,
        "mrr_at_10": mrr_sum / n_users if n_users else 0.0,
        "hit_rate_at_10": hr10_sum / n_users if n_users else 0.0,
        "avg_pool_size": total_cands / n_users if n_users else 0.0,
        "rec_coverage_pct": (100.0 * users_with_cands / n_users) if n_users else 0.0,
        "pct_fewer_than_k": (
            (100.0 * users_fewer_than_k / n_users) if n_users else 0.0
        ),
        "unique_catalog_items": len(unique_items),
        "catalog_coverage_pct": (
            (100.0 * len(unique_items) / total_catalog_items)
            if total_catalog_items
            else 0.0
        ),
        "avg_distinct_categories": (
            distinct_cats_sum / n_users if n_users else 0.0
        ),
        "relevant_hits": micro_hits,
        "total_relevant_items": micro_total_rel,
    }
    if extra:
        row.update(extra)
    return row


def run_evaluation() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("Loading train/validation interactions and catalog metadata...")
    train_rows = load_train_rows(DEFAULT_TRAIN_PATH)
    val_rows = load_validation_rows(VALIDATION_PATH)
    item_categories, item_metadata = load_item_metadata(DEFAULT_ITEMS_PATH)
    total_catalog_items = len(item_metadata)

    warm_histories, seen_by_user, warm_gt, cold_gt = build_user_splits(
        train_rows, val_rows
    )
    del val_rows, item_metadata

    segment_users: dict[str, list[int]] = {
        "warm_multi_history_ge2": [],
        "warm_single_history_eq1": [],
        "warm_negative_only": [],
    }
    for uid, hist in warm_histories.items():
        has_pos = any(
            row.get("rating") is None or float(row["rating"]) >= 3.0 for row in hist
        )
        if not has_pos:
            segment_users["warm_negative_only"].append(uid)
        elif len(hist) == 1:
            segment_users["warm_single_history_eq1"].append(uid)
        else:
            segment_users["warm_multi_history_ge2"].append(uid)
    warm_uids = list(warm_histories.keys())
    print(
        f"Validation warm users: {len(warm_histories):,} | "
        f"Validation cold-start users: {len(cold_gt):,} | "
        f"Catalog items: {total_catalog_items:,}",
        flush=True,
    )

    print("Fitting/loading generators...", flush=True)
    pop_rec = PopularityRecommender().fit(train_rows, item_categories=item_categories)
    pop_global_gen = PopularityCandidateGenerator(
        pop_rec, name="popularity", infer_category_from_history=False
    )
    global_pop_top_200 = [
        c.item_id
        for c in pop_global_gen.generate(
            user_id=0, k=200, history=[], exclude_seen=False
        )
    ]

    max_k = max(POOL_SIZES)
    raw_pools: dict[str, dict[int, list[SourceCandidate]]] = {}
    retrieval_times_s: dict[str, float] = {}

    def _run_source(name: str, gen, histories: dict[int, list[dict[str, object]]]) -> None:
        print(
            f"Retrieving top-{max_k} raw candidates from '{name}' for {len(histories):,} warm users...",
            flush=True,
        )
        t0 = time.perf_counter()
        raw_pools[name] = gen.generate_batch(
            histories,
            k=max_k,
            exclude_seen=True,
        )
        elapsed = time.perf_counter() - t0
        retrieval_times_s[name] = elapsed
        print(f"  Completed '{name}' in {elapsed:.2f}s", flush=True)

    # Free heavy train_rows dict list once Popularity is fitted, and run sources one at a time
    # so embeddings + ALS factors do not contend for Windows physical RAM simultaneously.
    del train_rows
    gc.collect()
    _run_source("popularity", pop_global_gen, warm_histories)
    del pop_rec, pop_global_gen
    gc.collect()

    cb_gen = ContentBasedCandidateGenerator.from_embeddings(
        DEFAULT_EMBEDDINGS_PATH, batch_size=256
    )
    _run_source("content_based", cb_gen, warm_histories)
    del cb_gen
    gc.collect()

    iicf_gen = ItemItemCFCandidateGenerator.from_artifact(DEFAULT_IICF_DIR)
    _run_source("item_item_cf", iicf_gen, warm_histories)
    del iicf_gen
    gc.collect()

    als_gen = ImplicitALSCandidateGenerator.from_artifact(DEFAULT_ALS_DIR)
    _run_source("implicit_als", als_gen, warm_histories)
    del als_gen, warm_histories
    gc.collect()

    # 1. Evaluate each individual source at K = 10, 50, 100, 200, 500
    source_rows: list[dict[str, object]] = []
    for name in SOURCES:
        source_map = raw_pools[name]
        for k_val in (10, *POOL_SIZES):
            preds = {
                uid: [c.item_id for c in source_map.get(uid, [])[:k_val]]
                for uid in warm_uids
            }
            source_rows.append(
                score_candidate_lists(
                    label=name,
                    pool_k=k_val,
                    predictions=preds,
                    ground_truth=warm_gt,
                    item_categories=item_categories,
                    total_catalog_items=total_catalog_items,
                    extra={"batch_retrieval_seconds": retrieval_times_s[name]},
                )
            )
    pl.DataFrame(source_rows).write_csv(REPORTS_DIR / "source_metrics.csv")

    # 2. Evaluate fusion strategies across K in {50, 100, 200, 500}
    fusion_configs: list[tuple[str, str, dict[str, float] | None, int]] = [
        ("union_equal", "union", None, 60),
        ("minmax_equal", "minmax_weighted", None, 60),
        ("rank_equal", "rank_weighted", None, 60),
        ("rrf_equal_k60", "rrf", None, 60),
        (
            "rrf_weighted_k60",
            "rrf",
            {
                "popularity": 1.2,
                "content_based": 1.5,
                "item_item_cf": 0.7,
                "implicit_als": 0.8,
            },
            60,
        ),
    ]

    fusion_rows: list[dict[str, object]] = []
    for pool_k in POOL_SIZES:
        per_source_limit = pool_k
        for label, strategy, weights, rrf_k in fusion_configs:
            t_merge = time.perf_counter()
            preds: dict[int, list[int]] = {}
            for uid in warm_uids:
                per_user_sources = {
                    src: raw_pools[src].get(uid, [])[:per_source_limit]
                    for src in SOURCES
                }
                merged = merge_candidates(
                    per_user_sources,
                    max_candidates=pool_k,
                    fusion_strategy=strategy,
                    source_weights=weights,
                    rrf_k=rrf_k,
                    seen_items=seen_by_user[uid],
                    exclude_seen=True,
                )
                preds[uid] = [c.item_id for c in merged]
            merge_s = time.perf_counter() - t_merge
            print(f"  Fusion k={pool_k} {label}: {merge_s:.2f}s", flush=True)
            fusion_rows.append(
                score_candidate_lists(
                    label=label,
                    pool_k=pool_k,
                    predictions=preds,
                    ground_truth=warm_gt,
                    item_categories=item_categories,
                    total_catalog_items=total_catalog_items,
                    extra={
                        "fusion_strategy": strategy,
                        "merge_seconds": merge_s,
                    },
                )
            )
            del preds
            gc.collect()
    pl.DataFrame(fusion_rows).write_csv(REPORTS_DIR / "fusion_comparison.csv")

    # 3. Source contribution & overlap analysis at standard operating pool K=200
    op_k = 200
    source_contrib_counts: Counter[str] = Counter()
    unique_contrib_counts: Counter[str] = Counter()
    source_rel_hits: Counter[str] = Counter()
    unique_rel_hits: Counter[str] = Counter()
    pairwise_overlap_sum: Counter[tuple[str, str]] = Counter()
    total_merged_items = 0

    for uid, relevant in warm_gt.items():
        per_user_sources = {
            src: raw_pools[src].get(uid, [])[:op_k] for src in SOURCES
        }
        per_src_sets = {
            src: {c.item_id for c in cands} for src, cands in per_user_sources.items()
        }
        merged = merge_candidates(
            per_user_sources,
            max_candidates=op_k,
            fusion_strategy="rrf",
            seen_items=seen_by_user[uid],
            exclude_seen=True,
        )
        total_merged_items += len(merged)
        for cand in merged:
            is_rel = cand.item_id in relevant
            for src in cand.sources:
                source_contrib_counts[src] += 1
                if is_rel:
                    source_rel_hits[src] += 1
            if len(cand.sources) == 1:
                only_src = cand.sources[0]
                unique_contrib_counts[only_src] += 1
                if is_rel:
                    unique_rel_hits[only_src] += 1

        for s1, s2 in itertools.combinations(SOURCES, 2):
            a, b = per_src_sets[s1], per_src_sets[s2]
            union_len = len(a | b)
            jacc = (len(a & b) / union_len) if union_len else 0.0
            pairwise_overlap_sum[(s1, s2)] += jacc

    contrib_rows: list[dict[str, object]] = []
    for src in SOURCES:
        raw_total = sum(len(raw_pools[src].get(uid, [])[:op_k]) for uid in warm_gt)
        contrib_rows.append(
            {
                "source": src,
                "pool_k": op_k,
                "raw_candidates_total": raw_total,
                "in_merged_pool_count": source_contrib_counts[src],
                "in_merged_pool_pct": (
                    100.0 * source_contrib_counts[src] / total_merged_items
                    if total_merged_items
                    else 0.0
                ),
                "unique_to_source_in_pool": unique_contrib_counts[src],
                "unique_in_pool_pct": (
                    100.0 * unique_contrib_counts[src] / total_merged_items
                    if total_merged_items
                    else 0.0
                ),
                "relevant_hits_in_pool": source_rel_hits[src],
                "unique_relevant_hits_in_pool": unique_rel_hits[src],
            }
        )
    pl.DataFrame(contrib_rows).write_csv(REPORTS_DIR / "source_contribution.csv")

    overlap_rows = [
        {
            "source_a": s1,
            "source_b": s2,
            "mean_jaccard_at_200": pairwise_overlap_sum[(s1, s2)] / len(warm_gt),
        }
        for s1, s2 in itertools.combinations(SOURCES, 2)
    ]
    pl.DataFrame(overlap_rows).write_csv(REPORTS_DIR / "source_overlap.csv")

    # 4. Leave-one-out + curated subset ablation study at K=200
    ablation_subsets: list[tuple[str, tuple[str, ...]]] = [
        ("all_four_sources", SOURCES),
        ("without_popularity", ("content_based", "item_item_cf", "implicit_als")),
        ("without_content_based", ("popularity", "item_item_cf", "implicit_als")),
        ("without_item_item_cf", ("popularity", "content_based", "implicit_als")),
        ("without_implicit_als", ("popularity", "content_based", "item_item_cf")),
        ("popularity_plus_content", ("popularity", "content_based")),
        ("popularity_plus_als", ("popularity", "implicit_als")),
        ("content_plus_item_item_cf", ("content_based", "item_item_cf")),
    ]
    ablation_rows: list[dict[str, object]] = []
    warm_rrf_200: dict[int, list[int]] = {}
    for label, active_srcs in ablation_subsets:
        preds: dict[int, list[int]] = {}
        for uid in warm_uids:
            per_user_sources = {
                src: raw_pools[src].get(uid, [])[:op_k] for src in active_srcs
            }
            merged = merge_candidates(
                per_user_sources,
                max_candidates=op_k,
                fusion_strategy="rrf",
                seen_items=seen_by_user[uid],
                exclude_seen=True,
            )
            preds[uid] = [c.item_id for c in merged]
        print(f"  Ablation k={op_k} {label} complete", flush=True)
        ablation_rows.append(
            score_candidate_lists(
                label=label,
                pool_k=op_k,
                predictions=preds,
                ground_truth=warm_gt,
                item_categories=item_categories,
                total_catalog_items=total_catalog_items,
                extra={"sources_used": ",".join(active_srcs)},
            )
        )
        if label == "all_four_sources":
            warm_rrf_200 = preds
        else:
            del preds
        gc.collect()
    pl.DataFrame(ablation_rows).write_csv(REPORTS_DIR / "ablation_study.csv")

    segment_rows: list[dict[str, object]] = []
    for seg_name, uids in segment_users.items():
        seg_gt = {uid: warm_gt[uid] for uid in uids}
        seg_preds = {uid: warm_rrf_200[uid] for uid in uids}
        segment_rows.append(
            score_candidate_lists(
                label=f"rrf_all_{seg_name}",
                pool_k=op_k,
                predictions=seg_preds,
                ground_truth=seg_gt,
                item_categories=item_categories,
                total_catalog_items=total_catalog_items,
                extra={"segment": seg_name},
            )
        )

    # True cold-start validation users (zero train history) receive popularity fallback.
    # Because their history & context are empty, every cold-start user gets the identical
    # top-N global popularity pool, making full-91,783 evaluation O(N_cold) in <1s.
    cold_preds = {uid: global_pop_top_200 for uid in cold_gt}
    segment_rows.append(
        score_candidate_lists(
            label="cold_start_popularity_fallback",
            pool_k=op_k,
            predictions=cold_preds,
            ground_truth=cold_gt,
            item_categories=item_categories,
            total_catalog_items=total_catalog_items,
            extra={"segment": "cold_start_zero_history_all"},
        )
    )
    pl.DataFrame(segment_rows).write_csv(REPORTS_DIR / "segment_evaluation.csv")

    cfg_out = CandidatePoolConfig(max_candidates=200, fusion_strategy="rrf")
    total_s = time.perf_counter() - t_start
    print(f"All Phase 5 evaluations saved to {REPORTS_DIR} in {total_s:.2f}s (default pool max={cfg_out.max_candidates}).")


if __name__ == "__main__":
    run_evaluation()
