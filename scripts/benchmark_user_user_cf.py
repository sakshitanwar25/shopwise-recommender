from __future__ import annotations

import argparse
import random
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k
from src.features.interaction_matrix import InteractionMatrixData
from src.recommenders.item_item_cf import ItemItemCFRecommender

INTERACTION_MATRIX_DIR = Path("data/models/interaction_matrix")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bounded feasibility benchmark for query-time sparse User-User CF."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-deg1", type=int, default=150)
    parser.add_argument("--n-deg2-5", type=int, default=100)
    parser.add_argument("--n-deg-gt5", type=int, default=50)
    return parser.parse_args()


def sample_validation_users(
    data: InteractionMatrixData,
    val_df: pl.DataFrame,
    n_deg1: int,
    n_deg2_5: int,
    n_deg_gt5: int,
    seed: int,
) -> tuple[list[int], dict[int, set[int]], dict[int, str]]:
    """Sample warm validation users stratified by positive training degree."""
    held_out: dict[int, set[int]] = {}
    for row in val_df.select(["user_id", "item_id"]).iter_rows(named=True):
        uid = int(row["user_id"])
        if data.user_index(uid) is not None:
            held_out.setdefault(uid, set()).add(int(row["item_id"]))

    row_nnz = np.diff(data.matrix.indptr)
    bucket_1: list[int] = []
    bucket_2_5: list[int] = []
    bucket_gt5: list[int] = []

    for uid in sorted(held_out):
        idx = data.user_index(uid)
        assert idx is not None
        deg = int(row_nnz[idx])
        if deg == 1:
            bucket_1.append(uid)
        elif 2 <= deg <= 5:
            bucket_2_5.append(uid)
        elif deg > 5:
            bucket_gt5.append(uid)

    rng = random.Random(seed)
    s_1 = rng.sample(bucket_1, min(n_deg1, len(bucket_1)))
    s_2_5 = rng.sample(bucket_2_5, min(n_deg2_5, len(bucket_2_5)))
    s_gt5 = rng.sample(bucket_gt5, min(n_deg_gt5, len(bucket_gt5)))

    sampled = s_1 + s_2_5 + s_gt5
    buckets = {
        **{u: "deg=1" for u in s_1},
        **{u: "deg=2..5" for u in s_2_5},
        **{u: "deg>5" for u in s_gt5},
    }
    return sampled, held_out, buckets


def benchmark_config(
    data: InteractionMatrixData,
    sampled_users: list[int],
    held_out: dict[int, set[int]],
    metric: str,
    min_overlap: int,
    top_n_neighbors: int,
    use_iif: bool,
    k: int = 10,
) -> dict[str, float | int | str]:
    """Run query-time sparse user similarity and scoring on sampled users."""
    R = data.matrix
    B = R.copy()
    B.data = np.ones(B.nnz, dtype=np.float32)

    if use_iif:
        item_deg = np.asarray(B.sum(axis=0)).ravel().astype(np.float32)
        log_deg = np.log1p(item_deg)
        iif = np.divide(
            1.0,
            log_deg,
            out=np.zeros_like(log_deg, dtype=np.float32),
            where=item_deg > 0,
        ).astype(np.float32)
        R_sim = R.multiply(iif).tocsr()
    else:
        R_sim = R

    R_sim_T = R_sim.T.tocsr()
    B_T = B.T.tocsr()

    user_norms = np.sqrt(np.asarray(R_sim.power(2).sum(axis=1)).ravel()).astype(np.float32)
    user_bin_deg = np.asarray(B.sum(axis=1)).ravel().astype(np.float32)

    latencies_ms: list[float] = []
    cand_counts: list[int] = []
    valid_neighbor_1 = 0
    valid_neighbor_2 = 0
    users_with_recs = 0

    p10_sum = 0.0
    r10_sum = 0.0
    ndcg10_sum = 0.0
    hr10_sum = 0.0

    tracemalloc.start()
    for uid in sampled_users:
        t0 = time.perf_counter()
        u_idx = data.user_index(uid)
        assert u_idx is not None
        u_row_sim = R_sim[u_idx]
        u_row_bin = B[u_idx]

        # Co-occurrence with all other users via sparse vector @ transpose
        ov_vec = (u_row_bin @ B_T).tocoo()
        # Exclude self and apply min_overlap
        mask = (ov_vec.col != u_idx) & (ov_vec.data >= min_overlap)
        cand_users = ov_vec.col[mask]
        overlaps = ov_vec.data[mask].astype(np.float32, copy=False)
        cand_counts.append(len(cand_users))

        recs: list[int] = []
        if len(cand_users) > 0:
            if metric == "cosine":
                dot_vec = (u_row_sim @ R_sim_T[:, cand_users]).toarray().ravel()
                denom = user_norms[u_idx] * user_norms[cand_users]
                sims = np.divide(
                    dot_vec,
                    denom,
                    out=np.zeros_like(dot_vec, dtype=np.float32),
                    where=denom > 0.0,
                )
            else:  # jaccard
                union = user_bin_deg[u_idx] + user_bin_deg[cand_users] - overlaps
                sims = np.divide(
                    overlaps,
                    union,
                    out=np.zeros_like(overlaps, dtype=np.float32),
                    where=union > 0.0,
                )

            pos_mask = np.isfinite(sims) & (sims > 0.0)
            valid_users = cand_users[pos_mask]
            valid_sims = sims[pos_mask]

            if len(valid_users) >= 1:
                valid_neighbor_1 += 1
            if len(valid_users) >= 2:
                valid_neighbor_2 += 1

            if len(valid_users) > 0:
                if len(valid_users) > top_n_neighbors:
                    top_pos = np.argpartition(-valid_sims, top_n_neighbors - 1)[
                        :top_n_neighbors
                    ]
                    valid_users = valid_users[top_pos]
                    valid_sims = valid_sims[top_pos]

                # Score items from selected neighbors
                sim_vec = sp.csr_matrix(
                    (
                        valid_sims.astype(np.float32),
                        (np.zeros(len(valid_users), dtype=np.int32), valid_users),
                    ),
                    shape=(1, data.n_users),
                    dtype=np.float32,
                )
                item_scores = (sim_vec @ R).tocoo()
                seen_cols = set(data.user_seen_indices(uid).tolist())

                cand_cols = item_scores.col
                scores = item_scores.data
                unseen_mask = np.fromiter(
                    (int(c) not in seen_cols for c in cand_cols),
                    dtype=bool,
                    count=len(cand_cols),
                )
                cand_cols = cand_cols[unseen_mask]
                scores = scores[unseen_mask]

                if len(cand_cols) > 0:
                    cand_ids = data.item_ids[cand_cols]
                    order = np.lexsort((cand_ids, -scores))
                    recs = [int(iid) for iid in cand_ids[order[:k]]]

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if recs:
            users_with_recs += 1
        rel = held_out[uid]
        p10_sum += precision_at_k(recs, rel, k)
        r10_sum += recall_at_k(recs, rel, k)
        ndcg10_sum += ndcg_at_k(recs, rel, k)
        hr10_sum += hit_rate_at_k(recs, rel, k)

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n = len(sampled_users)
    lat_arr = np.asarray(latencies_ms)
    cand_arr = np.asarray(cand_counts)
    return {
        "metric": metric,
        "min_overlap": min_overlap,
        "top_n": top_n_neighbors,
        "iif": use_iif,
        "n_sampled": n,
        "mean_cands": float(cand_arr.mean()),
        "p50_cands": float(np.median(cand_arr)),
        "max_cands": int(cand_arr.max()),
        "pct_ge1_neighbor": valid_neighbor_1 / n,
        "pct_ge2_neighbors": valid_neighbor_2 / n,
        "pct_with_recs": users_with_recs / n,
        "avg_ms": float(lat_arr.mean()),
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "peak_traced_mb": peak_mem_bytes / (1024 * 1024),
        "p10": p10_sum / n,
        "r10": r10_sum / n,
        "ndcg10": ndcg10_sum / n,
        "hr10": hr10_sum / n,
    }


def main() -> None:
    args = parse_args()
    data = InteractionMatrixData.load(INTERACTION_MATRIX_DIR)
    val_df = pl.read_parquet(VALIDATION_PATH, columns=["user_id", "item_id"])

    sampled, held_out, buckets = sample_validation_users(
        data, val_df, args.n_deg1, args.n_deg2_5, args.n_deg_gt5, args.seed
    )
    print(f"Stratified validation sample: {len(sampled)} users")
    for b in ("deg=1", "deg=2..5", "deg>5"):
        cnt = sum(1 for u in sampled if buckets[u] == b)
        print(f"  {b:<10}: {cnt}")

    configs = [
        ("cosine", 1, 10, False),
        ("cosine", 1, 20, False),
        ("cosine", 1, 50, False),
        ("cosine", 2, 20, False),
        ("cosine", 3, 20, False),
        ("jaccard", 1, 20, False),
        ("jaccard", 2, 20, False),
        ("cosine", 1, 20, True),
        ("cosine", 2, 20, True),
    ]

    results = []
    print("\nRunning query-time User-User CF benchmark...")
    for metric, min_ov, top_n, use_iif in configs:
        res = benchmark_config(
            data, sampled, held_out, metric, min_ov, top_n, use_iif
        )
        results.append(res)
        print(
            f"{metric:<7} ov>={min_ov} N={top_n:<2} iif={use_iif!s:<5} | "
            f"cands={res['mean_cands']:6.1f} (max={res['max_cands']:4d}) | "
            f">=1nb={res['pct_ge1_neighbor']:6.1%} >=2nb={res['pct_ge2_neighbors']:6.1%} "
            f"recs={res['pct_with_recs']:6.1%} | "
            f"avg={res['avg_ms']:5.2f}ms p95={res['p95_ms']:5.2f}ms | "
            f"NDCG@10={res['ndcg10']:.6f} HR@10={res['hr10']:.6f}"
        )

    # Compare Item-Item CF on the exact same 300 sampled users
    iicf = ItemItemCFRecommender(
        similarity_metric="shrinkage_cooccurrence",
        top_n_neighbors=50,
        min_cooccurrence=1,
        shrinkage=10.0,
    ).fit(data)

    t0 = time.perf_counter()
    p10 = r10 = ndcg10 = hr10 = with_recs = 0.0
    for uid in sampled:
        recs = iicf.recommend(uid, k=10)
        if recs:
            with_recs += 1
        rel = held_out[uid]
        p10 += precision_at_k(recs, rel, 10)
        r10 += recall_at_k(recs, rel, 10)
        ndcg10 += ndcg_at_k(recs, rel, 10)
        hr10 += hit_rate_at_k(recs, rel, 10)
    iicf_ms = ((time.perf_counter() - t0) * 1000.0) / len(sampled)
    n = len(sampled)
    print(
        f"\nItem-Item CF on same {n} users: recs={with_recs/n:6.1%} | "
        f"avg={iicf_ms:5.2f}ms | P@10={p10/n:.6f} NDCG@10={ndcg10/n:.6f} HR@10={hr10/n:.6f}"
    )

    out_dir = Path("reports/phase-4")
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(results).write_csv(out_dir / "user_user_cf_benchmark.csv")
    print(f"Saved benchmark results to: {out_dir / 'user_user_cf_benchmark.csv'}")


if __name__ == "__main__":
    main()
