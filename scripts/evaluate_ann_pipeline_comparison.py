"""Compare Exact ContentBased retrieval vs FAISS HNSW ANN inside the Phase 5/6 pipeline."""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.api.config import ApiSettings
from src.api.services.model_service import CompactHistoryStore, ProductCatalog
from src.candidate_generation import (
    CandidateGenerationOrchestrator,
    CandidatePoolConfig,
    ContentBasedCandidateGenerator,
    ImplicitALSCandidateGenerator,
    ItemItemCFCandidateGenerator,
    PopularityCandidateGenerator,
    SourceConfig,
)
from src.evaluation.metrics import (
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.ranking import (
    BaseRanker,
    HistoricalStatisticsStore,
    RankedRecommendationEngine,
    RankingFeatureExtractor,
)
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.item_item_cf import ItemItemCFRecommender
from src.recommenders.popularity import PopularityRecommender
from src.retrieval import load_vector_index


def run_comparison(
    *,
    n_users: int = 300,
    k: int = 10,
    pool_k: int = 200,
    seed: int = 42,
    output_dir: Path = Path("reports/phase-8"),
) -> list[dict[str, Any]]:
    settings = ApiSettings(load_models_on_startup=False)
    catalog = ProductCatalog.from_parquet(settings.items_path)
    train_df = pl.read_parquet(
        settings.train_path,
        columns=["user_id", "item_id", "event_type", "rating", "event_ts"],
    )
    history_store = CompactHistoryStore.from_dataframe(train_df)
    train_rows = train_df.to_dicts()
    del train_df

    val_df = pl.read_parquet(settings.train_path.parent / "validation_interactions.parquet")
    val_truth_all: dict[int, set[int]] = defaultdict(set)
    for row in val_df.select(["user_id", "item_id"]).to_dicts():
        val_truth_all[int(row["user_id"])].add(int(row["item_id"]))

    train_user_set = set(np.unique(history_store._user_ids).tolist())
    warm_val_users = sorted(uid for uid in val_truth_all if uid in train_user_set)
    rng = np.random.default_rng(seed)
    if len(warm_val_users) > n_users:
        chosen_idx = rng.choice(len(warm_val_users), size=n_users, replace=False)
        eval_users = [warm_val_users[int(i)] for i in sorted(chosen_idx)]
    else:
        eval_users = warm_val_users

    histories = {uid: history_store.get_user_history(uid) for uid in eval_users}

    pop_rec = PopularityRecommender(decay_rate=0.001).fit(train_rows, item_categories=catalog.categories)
    stats_store = HistoricalStatisticsStore.from_interactions(
        train_rows,
        item_categories=catalog.categories,
        decay_rate=0.001,
        track_user_ids=set(eval_users),
    )
    del train_rows

    iicf_rec = ItemItemCFRecommender.load(settings.item_item_cf_dir)
    als_rec = ImplicitMFRecommender.load(settings.implicit_als_dir).validate_and_cache_inference_state()
    ranker = BaseRanker.load(settings.ranker_dir)

    pop_gen = PopularityCandidateGenerator(
        pop_rec,
        item_categories=catalog.categories,
        infer_category_from_history=True,
    )
    iicf_gen = ItemItemCFCandidateGenerator(iicf_rec)
    als_gen = ImplicitALSCandidateGenerator(als_rec)

    pool_cfg = CandidatePoolConfig(
        sources={
            "popularity": SourceConfig(enabled=True, top_n=pool_k, weight=1.2),
            "content_based": SourceConfig(enabled=True, top_n=pool_k, weight=1.5),
            "item_item_cf": SourceConfig(enabled=True, top_n=pool_k, weight=0.7),
            "implicit_als": SourceConfig(enabled=True, top_n=pool_k, weight=0.8),
        },
        max_candidates=pool_k,
        fusion_strategy="rrf",
        rrf_k=60,
        failure_policy="isolate",
        enable_fallback=True,
        fallback_source="popularity",
        min_candidates_before_fallback=1,
    )

    cb_exact = ContentBasedRecommender(embeddings_path=settings.embeddings_path).fit()
    ann_idx = load_vector_index(settings.ann_index_dir)
    cb_ann = ContentBasedRecommender.from_vector_index(ann_idx, embeddings_path=settings.embeddings_path)

    rows_out: list[dict[str, Any]] = []
    pools_by_mode: dict[str, dict[int, list[int]]] = {}
    recs_by_mode: dict[str, dict[int, list[int]]] = {}

    for mode_name, cb_rec in [("exact_content_pipeline", cb_exact), ("ann_hnsw_pipeline", cb_ann)]:
        cb_gen = ContentBasedCandidateGenerator(cb_rec, batch_size=64)
        orch = CandidateGenerationOrchestrator(
            generators={
                "popularity": pop_gen,
                "content_based": cb_gen,
                "item_item_cf": iicf_gen,
                "implicit_als": als_gen,
            },
            config=pool_cfg,
            fallback_generator=pop_gen,
        )
        feat_ext = RankingFeatureExtractor(
            stats_store=stats_store,
            item_metadata=catalog.static_meta,
            content_recommender=cb_rec,
            als_recommender=als_rec,
        )
        engine = RankedRecommendationEngine(
            orchestrator=orch,
            feature_extractor=feat_ext,
            ranker=ranker,
            cold_start_policy=settings.cold_start_policy,
        )

        # Warm-up 1 call
        engine.recommend(eval_users[0], k=k, history=histories[eval_users[0]])

        lat_ms: list[float] = []
        cb_lat_ms: list[float] = []
        p10, r10, n10, hr10, rr, cand_r200 = [], [], [], [], [], []
        pools_by_mode[mode_name] = {}
        recs_by_mode[mode_name] = {}

        for uid in eval_users:
            hist = histories[uid]
            rel = val_truth_all[uid]

            t_cb0 = time.perf_counter()
            cb_cands = cb_gen.generate(uid, k=pool_k, history=hist, exclude_seen=True)
            cb_lat_ms.append((time.perf_counter() - t_cb0) * 1000.0)
            pools_by_mode[mode_name][uid] = [c.item_id for c in cb_cands]

            t0 = time.perf_counter()
            pool_res = orch.generate_for_user(uid, history=hist)
            ranked_res = engine.rank_candidate_pool(user_id=uid, pool_result=pool_res, k=k, history=hist)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            pool_ids = [c.item_id for c in pool_res.candidates]
            cand_r200.append(recall_at_k(pool_ids, rel, pool_k))

            rec_ids = [rec.item_id for rec in ranked_res.recommendations]
            recs_by_mode[mode_name][uid] = rec_ids
            p10.append(precision_at_k(rec_ids, rel, k))
            r10.append(recall_at_k(rec_ids, rel, k))
            n10.append(ndcg_at_k(rec_ids, rel, k))
            hr10.append(hit_rate_at_k(rec_ids, rel, k))
            rr.append(mrr(rec_ids, rel))

        rows_out.append(
            {
                "mode": mode_name,
                "n_users": len(eval_users),
                "cb_p50_ms": float(np.percentile(cb_lat_ms, 50.0)),
                "pipeline_mean_ms": float(np.mean(lat_ms)),
                "pipeline_p50_ms": float(np.percentile(lat_ms, 50.0)),
                "pipeline_p95_ms": float(np.percentile(lat_ms, 95.0)),
                "candidate_recall_200": float(np.mean(cand_r200)),
                "precision_10": float(np.mean(p10)),
                "recall_10": float(np.mean(r10)),
                "ndcg_10": float(np.mean(n10)),
                "hit_rate_10": float(np.mean(hr10)),
                "mrr": float(np.mean(rr)),
            }
        )

    cb_overlaps = [
        len(set(pools_by_mode["exact_content_pipeline"][uid]) & set(pools_by_mode["ann_hnsw_pipeline"][uid]))
        / max(1, len(pools_by_mode["exact_content_pipeline"][uid]))
        for uid in eval_users
    ]
    top10_overlaps = [
        len(set(recs_by_mode["exact_content_pipeline"][uid]) & set(recs_by_mode["ann_hnsw_pipeline"][uid]))
        / max(1, len(recs_by_mode["exact_content_pipeline"][uid]))
        for uid in eval_users
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ann_vs_exact_pipeline_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        for r in rows_out:
            writer.writerow({k_col: f"{v:.6f}" if isinstance(v, float) else v for k_col, v in r.items()})

    md_path = output_dir / "ann_vs_exact_pipeline_comparison.md"
    md_lines = [
        "# Exact vs ANN End-to-End Pipeline Comparison (Phase 5 + Phase 6)",
        "",
        f"- **Evaluation Users:** `{len(eval_users)}` warm validation users (`seed={seed}`)",
        f"- **Content Candidate Pool Overlap@{pool_k}:** `{float(np.mean(cb_overlaps)):.4f}`",
        f"- **Final Top-{k} Ranked Overlap:** `{float(np.mean(top10_overlaps)):.4f}`",
        "",
        "| Mode | CB P50 (ms) | Pipeline P50 (ms) | Pipeline P95 (ms) | CandRecall@200 | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | MRR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows_out:
        md_lines.append(
            f"| `{r['mode']}` | {r['cb_p50_ms']:.3f} | {r['pipeline_p50_ms']:.3f} | {r['pipeline_p95_ms']:.3f} | "
            f"{r['candidate_recall_200']:.5f} | {r['precision_10']:.5f} | {r['recall_10']:.5f} | "
            f"{r['ndcg_10']:.5f} | {r['hit_rate_10']:.5f} | {r['mrr']:.5f} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Exact vs ANN candidate generation end-to-end.")
    parser.add_argument("--n-users", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--pool-k", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/phase-8"))
    args = parser.parse_args()
    run_comparison(n_users=args.n_users, k=args.k, pool_k=args.pool_k, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
