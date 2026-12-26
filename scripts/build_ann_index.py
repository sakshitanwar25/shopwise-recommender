"""Build and persist the FAISS vector index from precomputed MiniLM item embeddings."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import psutil

from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.index_builder import build_vector_index
from src.retrieval.index_config import VectorIndexConfig


def build_and_save_ann_index(
    *,
    embeddings_path: Path = Path("data/processed/item_embeddings_v2.parquet"),
    items_path: Path = Path("data/processed/enriched_items.parquet"),
    output_dir: Path = Path("data/models/ann_index"),
    backend: str = "faiss_hnsw",
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
    ivf_nlist: int = 256,
    ivf_nprobe: int = 16,
) -> dict[str, object]:
    proc = psutil.Process(os.getpid())
    rss_before_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)

    t0 = time.perf_counter()
    store = EmbeddingStore.from_parquet(embeddings_path, items_path=items_path)
    load_s = time.perf_counter() - t0

    config = VectorIndexConfig(
        backend=backend,  # type: ignore[arg-type]
        hnsw_m=hnsw_m,
        ef_construction=ef_construction,
        ef_search=ef_search,
        ivf_nlist=ivf_nlist,
        ivf_nprobe=ivf_nprobe,
    )

    t_build = time.perf_counter()
    index = build_vector_index(store=store, config=config)
    build_s = time.perf_counter() - t_build
    rss_after_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)

    t_save = time.perf_counter()
    index.save(output_dir)
    save_s = time.perf_counter() - t_save

    disk_mb = sum(
        p.stat().st_size for p in output_dir.rglob("*") if p.is_file()
    ) / (1024.0 * 1024.0)

    summary: dict[str, object] = {
        "backend": config.backend,
        "hnsw_m": config.hnsw_m,
        "ef_construction": config.ef_construction,
        "ef_search": config.ef_search,
        "ivf_nlist": config.ivf_nlist,
        "ivf_nprobe": config.ivf_nprobe,
        "n_items": index.n_items,
        "dim": index.dim,
        "dropped_invalid_count": store.dropped_invalid_count,
        "n_categories": len(store.category_items),
        "load_seconds": round(load_s, 3),
        "build_seconds": round(build_s, 3),
        "save_seconds": round(save_s, 3),
        "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
        "disk_size_mb": round(disk_mb, 2),
        "output_dir": str(output_dir),
    }
    (output_dir / "build_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persisted FAISS ANN index.")
    parser.add_argument("--embeddings-path", type=Path, default=Path("data/processed/item_embeddings_v2.parquet"))
    parser.add_argument("--items-path", type=Path, default=Path("data/processed/enriched_items.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/ann_index"))
    parser.add_argument("--backend", choices=["exact", "faiss_hnsw", "faiss_ivf"], default="faiss_hnsw")
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--ivf-nlist", type=int, default=256)
    parser.add_argument("--ivf-nprobe", type=int, default=16)
    args = parser.parse_args()
    build_and_save_ann_index(
        embeddings_path=args.embeddings_path,
        items_path=args.items_path,
        output_dir=args.output_dir,
        backend=args.backend,
        hnsw_m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        ivf_nlist=args.ivf_nlist,
        ivf_nprobe=args.ivf_nprobe,
    )


if __name__ == "__main__":
    main()
