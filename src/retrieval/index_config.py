from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

IndexBackend = Literal["exact", "faiss_hnsw", "faiss_ivf"]


@dataclass(frozen=True, slots=True)
class VectorIndexConfig:
    """Configuration for exact and ANN vector retrieval indexes."""

    backend: IndexBackend = "faiss_hnsw"
    metric: Literal["cosine"] = "cosine"
    hnsw_m: int = 32
    ef_construction: int = 200
    ef_search: int = 64
    ivf_nlist: int = 256
    ivf_nprobe: int = 16
    oversample_factor: int = 4
    max_oversample_k: int = 2048
    exact_filter_fallback_threshold: int = 4096

    def __post_init__(self) -> None:
        if self.backend not in {"exact", "faiss_hnsw", "faiss_ivf"}:
            raise ValueError(f"Unsupported vector index backend: {self.backend}")
        if self.metric != "cosine":
            raise ValueError(f"Unsupported metric: {self.metric}")
        if self.hnsw_m <= 0 or self.ef_construction <= 0 or self.ef_search <= 0:
            raise ValueError("HNSW parameters must be positive integers")
        if self.ivf_nlist <= 0 or self.ivf_nprobe <= 0:
            raise ValueError("IVF parameters must be positive integers")
        if self.oversample_factor <= 0 or self.max_oversample_k <= 0:
            raise ValueError("Oversample parameters must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VectorIndexConfig:
        return cls(**payload)
