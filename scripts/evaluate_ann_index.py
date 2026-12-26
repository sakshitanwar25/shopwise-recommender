"""Evaluate exact vs FAISS ANN configurations across recall, latency, build time, and memory."""

from __future__ import annotations

import argparse
import csv
import gc
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from src.retrieval.embedding_store import EmbeddingStore, normalize_vectors
from src.retrieval.index_builder import build_vector_index, load_vector_index
from src.retrieval.index_config import VectorIndexConfig


def _recall_at_k(truth_ids: list[int], pred_ids: list[int], k: int) -> float:
    truth_top = truth_ids[:k]
    if not truth_top:
        return 1.0
    pred_top = set(pred_ids[:k])
    hits = sum(1 for iid in truth_top if iid in pred_top)
    return float(hits) / float(len(truth_top))


def _build_synthetic_user_queries(
    store: EmbeddingStore,
    *,
    n_queries: int,
    seed: int = 42,
) -> tuple[np.ndarray, list[set[int]]]:
    rng = np.random.default_rng(seed)
    queries: list[np.ndarray] = []
    excluded: list[set[int]] = []
    n_total = store.n_items
    for _ in range(n_queries):
        hist_len = int(rng.integers(1, 6))
        rows = rng.choice(n_total, size=hist_len, replace=False)
        weights = rng.uniform(0.5, 1.0, size=hist_len).astype(np.float32)
        profile = (store.embeddings[rows] * weights[:, None]).sum(axis=0)
        normed, _ = normalize_vectors(profile)
        queries.append(normed[0])
        excluded.append({int(store.item_ids[int(r)]) for r in rows})
    return np.vstack(queries), excluded


def run_evaluation(
    *,
    embeddings_path: Path = Path("data/processed/item_embeddings_v2.parquet"),
    items_path: Path = Path("data/processed/enriched_items.parquet"),
    n_queries: int = 200,
    output_dir: Path = Path("reports/phase-8"),
) -> list[dict[str, Any]]:
    proc = psutil.Process(os.getpid())
    store = EmbeddingStore.from_parquet(embeddings_path, items_path=items_path)
    query_matrix, excluded_sets = _build_synthetic_user_queries(store, n_queries=n_queries)

    # Group search-time sweeps under shared built graphs to avoid redundant index rebuilds.
    build_groups: list[tuple[VectorIndexConfig, list[tuple[str, dict[str, int]]]]] = [
        (
            VectorIndexConfig(backend="exact"),
            [("exact_cosine", {})],
        ),
        (
            VectorIndexConfig(backend="faiss_hnsw", hnsw_m=16, ef_construction=100, ef_search=64),
            [
                ("faiss_hnsw_m16_ef32", {"ef_search": 32}),
                ("faiss_hnsw_m16_ef64", {"ef_search": 64}),
            ],
        ),
        (
            VectorIndexConfig(backend="faiss_hnsw", hnsw_m=32, ef_construction=128, ef_search=64),
            [
                ("faiss_hnsw_m32_ef32", {"ef_search": 32}),
                ("faiss_hnsw_m32_ef64", {"ef_search": 64}),
                ("faiss_hnsw_m32_ef128", {"ef_search": 128}),
            ],
        ),
        (
            VectorIndexConfig(backend="faiss_ivf", ivf_nlist=256, ivf_nprobe=16),
            [
                ("faiss_ivf_n256_p16", {"ivf_nprobe": 16}),
                ("faiss_ivf_n256_p32", {"ivf_nprobe": 32}),
            ],
        ),
    ]

    ground_truth_100: list[list[int]] = []
    results: list[dict[str, Any]] = []

    for base_cfg, sweeps in build_groups:
        gc.collect()
        rss_before = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        t_build = time.perf_counter()
        idx = build_vector_index(store=store, config=base_cfg)
        build_s = time.perf_counter() - t_build
        rss_after = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        index_mem_mb = max(0.0, rss_after - rss_before)

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / base_cfg.backend
            idx.save(idx_dir)
            disk_mb = sum(p.stat().st_size for p in idx_dir.rglob("*") if p.is_file()) / (1024.0 * 1024.0)
            t_reload = time.perf_counter()
            reloaded = load_vector_index(idx_dir)
            reload_s = time.perf_counter() - t_reload

        for label, overrides in sweeps:
            if overrides:
                updated_cfg = VectorIndexConfig(
                    **{**base_cfg.to_dict(), **overrides}
                )
                reloaded.config = updated_cfg
                if reloaded._index is not None:  # type: ignore[attr-defined]
                    if updated_cfg.backend == "faiss_hnsw":
                        reloaded._index.hnsw.efSearch = updated_cfg.ef_search  # type: ignore[attr-defined]
                    elif updated_cfg.backend == "faiss_ivf":
                        reloaded._index.nprobe = updated_cfg.ivf_nprobe  # type: ignore[attr-defined]

            reloaded.search_vector(query_matrix[0], k=100, exclude_items=excluded_sets[0])

            latencies_ms: list[float] = []
            preds_100: list[list[int]] = []
            for q_i in range(n_queries):
                t_q = time.perf_counter()
                hits = reloaded.search_vector(query_matrix[q_i], k=100, exclude_items=excluded_sets[q_i])
                latencies_ms.append((time.perf_counter() - t_q) * 1000.0)
                preds_100.append([iid for iid, _ in hits])

            if label == "exact_cosine":
                ground_truth_100 = preds_100

            recall_10 = float(np.mean([_recall_at_k(gt, pr, 10) for gt, pr in zip(ground_truth_100, preds_100, strict=True)]))
            recall_20 = float(np.mean([_recall_at_k(gt, pr, 20) for gt, pr in zip(ground_truth_100, preds_100, strict=True)]))
            recall_50 = float(np.mean([_recall_at_k(gt, pr, 50) for gt, pr in zip(ground_truth_100, preds_100, strict=True)]))
            recall_100 = float(np.mean([_recall_at_k(gt, pr, 100) for gt, pr in zip(ground_truth_100, preds_100, strict=True)]))

            row = {
                "config_name": label,
                "backend": base_cfg.backend,
                "n_items": store.n_items,
                "dim": store.dim,
                "n_queries": n_queries,
                "recall_at_10": recall_10,
                "recall_at_20": recall_20,
                "recall_at_50": recall_50,
                "recall_at_100": recall_100,
                "mean_ms": float(np.mean(latencies_ms)),
                "p50_ms": float(np.percentile(latencies_ms, 50.0)),
                "p95_ms": float(np.percentile(latencies_ms, 95.0)),
                "build_s": build_s,
                "reload_s": reload_s,
                "index_mem_delta_mb": index_mem_mb,
                "disk_mb": disk_mb,
            }
            results.append(row)
            print(
                f"[{label}] R@10={recall_10:.4f} R@100={recall_100:.4f} "
                f"P50={row['p50_ms']:.3f}ms P95={row['p95_ms']:.3f}ms build={build_s:.2f}s disk={disk_mb:.1f}MB",
                flush=True,
            )

        del idx, reloaded
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ann_evaluation.csv"
    md_path = output_dir / "ann_evaluation.md"

    fieldnames = list(results[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    **r,
                    "recall_at_10": f"{r['recall_at_10']:.4f}",
                    "recall_at_20": f"{r['recall_at_20']:.4f}",
                    "recall_at_50": f"{r['recall_at_50']:.4f}",
                    "recall_at_100": f"{r['recall_at_100']:.4f}",
                    "mean_ms": f"{r['mean_ms']:.4f}",
                    "p50_ms": f"{r['p50_ms']:.4f}",
                    "p95_ms": f"{r['p95_ms']:.4f}",
                    "build_s": f"{r['build_s']:.3f}",
                    "reload_s": f"{r['reload_s']:.3f}",
                    "index_mem_delta_mb": f"{r['index_mem_delta_mb']:.2f}",
                    "disk_mb": f"{r['disk_mb']:.2f}",
                }
            )

    md_lines = [
        "# ANN Retrieval vs Exact Cosine Similarity Evaluation",
        "",
        f"- **Embeddings:** `{embeddings_path}` (`{store.n_items:,} x {store.dim}` normalized float32)",
        f"- **Queries:** `{n_queries}` weighted user-profile queries with seen-item exclusion (`k=100` ground truth via `ExactVectorIndex`)",
        "",
        "| Configuration | Backend | Recall@10 | Recall@20 | Recall@50 | Recall@100 | Mean (ms) | P50 (ms) | P95 (ms) | Build (s) | Reload (s) | RAM Delta (MB) | Disk (MB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['config_name']}` | `{r['backend']}` | "
            f"{r['recall_at_10']:.4f} | {r['recall_at_20']:.4f} | {r['recall_at_50']:.4f} | {r['recall_at_100']:.4f} | "
            f"{r['mean_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['build_s']:.2f} | {r['reload_s']:.2f} | {r['index_mem_delta_mb']:.1f} | {r['disk_mb']:.1f} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Exact vs FAISS ANN index variants.")
    parser.add_argument("--embeddings-path", type=Path, default=Path("data/processed/item_embeddings_v2.parquet"))
    parser.add_argument("--items-path", type=Path, default=Path("data/processed/enriched_items.parquet"))
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/phase-8"))
    args = parser.parse_args()
    run_evaluation(
        embeddings_path=args.embeddings_path,
        items_path=args.items_path,
        n_queries=args.n_queries,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
