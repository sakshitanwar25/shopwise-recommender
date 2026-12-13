from __future__ import annotations

import math
from collections.abc import Sequence


def normalize_minmax(scores: Sequence[float]) -> list[float]:
    """Min-max normalize finite scores into [0.0, 1.0].

    Non-finite values map to 0.0. When all finite scores are identical,
    each finite element receives 1.0 so single-item or tied sources retain
    a positive contribution proportional to their source weight.
    """
    if not scores:
        return []

    finite_vals = [float(s) for s in scores if math.isfinite(float(s))]
    if not finite_vals:
        return [0.0 for _ in scores]

    min_val = min(finite_vals)
    max_val = max(finite_vals)
    span = max_val - min_val

    if span <= 0.0:
        return [1.0 if math.isfinite(float(s)) else 0.0 for s in scores]

    return [
        (float(s) - min_val) / span if math.isfinite(float(s)) else 0.0
        for s in scores
    ]


def normalize_rank(ranks: Sequence[int], list_size: int | None = None) -> list[float]:
    """Convert 1-based ranks into monotonically decreasing scores in (0.0, 1.0].

    Uses (N - rank + 1) / N where rank=1 maps to 1.0 and rank=N maps to 1/N.
    """
    if not ranks:
        return []
    n_items = max(int(list_size) if list_size is not None else len(ranks), 1)
    result: list[float] = []
    for rank in ranks:
        if rank <= 0:
            result.append(0.0)
        else:
            bounded = min(rank, n_items)
            result.append(float(n_items - bounded + 1) / float(n_items))
    return result


def rrf_score(rank: int, rrf_k: int = 60) -> float:
    """Compute Reciprocal Rank Fusion score 1 / (rrf_k + rank) for 1-based rank."""
    if rank <= 0 or rrf_k <= 0:
        return 0.0
    return 1.0 / float(rrf_k + rank)
