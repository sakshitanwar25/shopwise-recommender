from __future__ import annotations

import argparse
import random
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k
from src.features.interaction_matrix import (
    InteractionMatrixData,
    build_interaction_matrix,
)
from src.recommenders.implicit_mf import ImplicitMFRecommender

TRAIN_PATH = Path("data/processed/train_interactions.parquet")
VALIDATION_PATH = Path("data/processed/validation_interactions.parquet")
REPORTS_DIR = Path("reports/phase-4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bounded PyTorch CPU feasibility benchmark for BPR-MF vs HKV ALS."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-users", type=int, default=1000)
    parser.add_argument("--total-users", type=int, default=50000)
    return parser.parse_args()


def sample_negative_items(
    pos_users: np.ndarray,
    n_items: int,
    user_pos_sets: list[set[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample negative item indices guaranteed not to collide with training positives."""
    neg_items = rng.integers(0, n_items, size=len(pos_users), dtype=np.int64)
    for idx, u_idx in enumerate(pos_users.tolist()):
        pos_set = user_pos_sets[u_idx]
        while int(neg_items[idx]) in pos_set:
            neg_items[idx] = int(rng.integers(0, n_items))
    return neg_items


def evaluate_factor_model(
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    data: InteractionMatrixData,
    eval_users: list[int],
    held_out: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    """Evaluate factor dot-product Top-K ranking on the bounded validation users."""
    p10 = r10 = ndcg10 = hr10 = 0.0
    n = len(eval_users)
    for uid in eval_users:
        u_idx = data.user_index(uid)
        assert u_idx is not None
        scores = (user_factors[u_idx] @ item_factors.T).astype(np.float64)
        seen_cols = data.user_seen_indices(uid)
        if seen_cols.size > 0:
            scores[seen_cols] = -np.inf
        top_pos = np.argpartition(-scores, k - 1)[:k]
        top_ids = data.item_ids[top_pos]
        top_scores = scores[top_pos]
        order = np.lexsort((top_ids, -top_scores))
        recs = [int(iid) for iid in top_ids[order[:k]]]
        rel = held_out[uid]
        p10 += precision_at_k(recs, rel, k)
        r10 += recall_at_k(recs, rel, k)
        ndcg10 += ndcg_at_k(recs, rel, k)
        hr10 += hit_rate_at_k(recs, rel, k)
    return {
        "precision_at_10": p10 / n,
        "recall_at_10": r10 / n,
        "ndcg_at_10": ndcg10 / n,
        "hit_rate_at_10": hr10 / n,
    }


def run_bpr_experiment(
    data: InteractionMatrixData,
    eval_users: list[int],
    held_out: dict[int, set[int]],
    factors: int,
    lr: float,
    reg: float,
    batch_size: int,
    epochs: int,
    seed: int,
) -> dict[str, float | int | str]:
    """Train and time a bounded PyTorch CPU BPR-MF run."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    coo = data.matrix.tocoo()
    pos_users = coo.row.astype(np.int64, copy=False)
    pos_items = coo.col.astype(np.int64, copy=False)
    n_pairs = len(pos_users)

    user_pos_sets: list[set[int]] = [set() for _ in range(data.n_users)]
    for u_idx, i_idx in zip(pos_users.tolist(), pos_items.tolist(), strict=True):
        user_pos_sets[u_idx].add(i_idx)

    tracemalloc.start()
    t0 = time.perf_counter()

    user_emb = torch.nn.Embedding(data.n_users, factors)
    item_emb = torch.nn.Embedding(data.n_items, factors)
    torch.nn.init.normal_(user_emb.weight, mean=0.0, std=0.01)
    torch.nn.init.normal_(item_emb.weight, mean=0.0, std=0.01)

    optimizer = torch.optim.Adam(
        list(user_emb.parameters()) + list(item_emb.parameters()),
        lr=lr,
    )

    epoch_losses: list[float] = []
    epoch_times: list[float] = []

    for _ in range(epochs):
        ep_start = time.perf_counter()
        perm = rng.permutation(n_pairs)
        shuffled_u = pos_users[perm]
        shuffled_pos = pos_items[perm]
        shuffled_neg = sample_negative_items(
            shuffled_u, data.n_items, user_pos_sets, rng
        )

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_pairs, batch_size):
            end = min(start + batch_size, n_pairs)
            u_t = torch.from_numpy(shuffled_u[start:end])
            pos_t = torch.from_numpy(shuffled_pos[start:end])
            neg_t = torch.from_numpy(shuffled_neg[start:end])

            u_vec = user_emb(u_t)
            pos_vec = item_emb(pos_t)
            neg_vec = item_emb(neg_t)

            pos_scores = torch.sum(u_vec * pos_vec, dim=1)
            neg_scores = torch.sum(u_vec * neg_vec, dim=1)

            bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
            reg_loss = reg * (
                u_vec.pow(2).sum(dim=1).mean()
                + pos_vec.pow(2).sum(dim=1).mean()
                + neg_vec.pow(2).sum(dim=1).mean()
            )
            loss = bpr_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        epoch_losses.append(total_loss / max(n_batches, 1))
        epoch_times.append(time.perf_counter() - ep_start)

    total_time = time.perf_counter() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    u_np = user_emb.weight.detach().cpu().numpy()
    i_np = item_emb.weight.detach().cpu().numpy()
    val_metrics = evaluate_factor_model(u_np, i_np, data, eval_users, held_out, k=10)
    param_mb = (u_np.nbytes + i_np.nbytes) / (1024 * 1024)

    return {
        "model": "bpr_mf",
        "factors": factors,
        "lr": lr,
        "reg": reg,
        "batch_size": batch_size,
        "epochs": epochs,
        "fit_seconds": total_time,
        "epoch_avg_s": float(np.mean(epoch_times)),
        "first_loss": epoch_losses[0],
        "final_loss": epoch_losses[-1],
        "param_mb": param_mb,
        "peak_traced_mb": peak_mem / (1024 * 1024),
        **val_metrics,
    }


def main() -> None:
    args = parse_args()
    print("Loading train and validation interactions...")
    train_df = pl.read_parquet(TRAIN_PATH)
    val_df = pl.read_parquet(VALIDATION_PATH, columns=["user_id", "item_id"])

    pos_train = train_df.filter(pl.col("rating") >= 3.0)
    pos_users_set = set(pos_train["user_id"].cast(pl.Int64).unique().to_list())

    held_out: dict[int, set[int]] = {}
    for row in val_df.iter_rows(named=True):
        uid = int(row["user_id"])
        if uid in pos_users_set:
            held_out.setdefault(uid, set()).add(int(row["item_id"]))

    rng = random.Random(args.seed)
    eval_users = sorted(rng.sample(sorted(held_out), min(args.val_users, len(held_out))))
    other_pool = sorted(pos_users_set - set(eval_users))
    extra_needed = max(0, args.total_users - len(eval_users))
    selected_users = set(eval_users) | set(
        rng.sample(other_pool, min(extra_needed, len(other_pool)))
    )

    sub_train = train_df.filter(pl.col("user_id").is_in(list(selected_users)))
    sub_data = build_interaction_matrix(
        sub_train,
        weighting="confidence_weighted",
        drop_inactive=True,
    )
    print(
        f"Bounded training matrix: {sub_data.n_users:,} users x {sub_data.n_items:,} items, "
        f"nnz={sub_data.nnz:,} (covering {len(eval_users):,} warm validation users)"
    )

    # 1. ALS baseline on the exact same bounded subset and 1,000 validation users
    tracemalloc.start()
    als = ImplicitMFRecommender(
        factors=32, regularization=0.1, alpha=40.0, iterations=10, random_state=args.seed
    ).fit(sub_data, compute_loss=True)
    _, als_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    als_metrics = evaluate_factor_model(
        als.user_factors, als.item_factors, sub_data, eval_users, held_out, k=10
    )

    results: list[dict[str, float | int | str]] = [
        {
            "model": "implicit_als",
            "factors": 32,
            "lr": 0.0,
            "reg": 0.1,
            "batch_size": 0,
            "epochs": 10,
            "fit_seconds": als.fit_duration_seconds,
            "epoch_avg_s": float(np.mean(als.iteration_durations)),
            "first_loss": als.objective_history[0],
            "final_loss": als.objective_history[-1],
            "param_mb": (als.user_factors.nbytes + als.item_factors.nbytes)
            / (1024 * 1024),
            "peak_traced_mb": als_peak / (1024 * 1024),
            **als_metrics,
        }
    ]
    print(
        f"\n[ALS baseline] fit={als.fit_duration_seconds:.2f}s "
        f"({np.mean(als.iteration_durations):.2f}s/iter) | "
        f"P@10={als_metrics['precision_at_10']:.6f} R@10={als_metrics['recall_at_10']:.6f} "
        f"NDCG@10={als_metrics['ndcg_at_10']:.6f} HR@10={als_metrics['hit_rate_at_10']:.6f}"
    )

    # 2. Controlled BPR-MF benchmark on PyTorch CPU
    bpr_configs = [
        (32, 0.01, 1e-4, 1024, 5),
        (32, 0.005, 1e-4, 1024, 10),
        (32, 0.01, 1e-3, 2048, 10),
        (64, 0.005, 1e-4, 2048, 10),
    ]

    for factors, lr, reg, batch_size, epochs in bpr_configs:
        res = run_bpr_experiment(
            data=sub_data,
            eval_users=eval_users,
            held_out=held_out,
            factors=factors,
            lr=lr,
            reg=reg,
            batch_size=batch_size,
            epochs=epochs,
            seed=args.seed,
        )
        results.append(res)
        print(
            f"[BPR f={factors:<2} lr={lr:<5} reg={reg:<6} bs={batch_size:<4} ep={epochs:<2}] "
            f"fit={res['fit_seconds']:.2f}s ({res['epoch_avg_s']:.2f}s/ep) | "
            f"loss {res['first_loss']:.4f}->{res['final_loss']:.4f} | "
            f"P@10={res['precision_at_10']:.6f} NDCG@10={res['ndcg_at_10']:.6f} HR@10={res['hit_rate_at_10']:.6f}"
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS_DIR / "bpr_benchmark.csv"
    pl.DataFrame(results).write_csv(out_csv)
    print(f"\nSaved BPR benchmark results to: {out_csv}")


if __name__ == "__main__":
    main()
