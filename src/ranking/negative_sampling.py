from __future__ import annotations

import numpy as np

from src.candidate_generation.schemas import MergedCandidate


def sample_group_candidates(
    candidates: list[MergedCandidate],
    item_labels: dict[int, int],
    *,
    max_negatives: int | None = 60,
    hard_negative_fraction: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[list[MergedCandidate], list[int]]:
    """Retain all relevant candidates and reproducibly sample non-relevant negatives.

    Candidates with unobserved target interactions receive label 0. To avoid
    excessive class imbalance while keeping strong hard negatives, retains:
    - All positive candidates (`label > 0`) deduplicated by `item_id`.
    - Up to `max_negatives` unobserved candidates, split between top-ranked hard
      negatives (by Phase 5 candidate order) and uniformly sampled pool negatives.
    """
    if max_negatives is not None and max_negatives < 0:
        raise ValueError("max_negatives must be non-negative or None")
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must be in [0.0, 1.0]")

    seen_ids: set[int] = set()
    positives: list[tuple[MergedCandidate, int]] = []
    negatives: list[MergedCandidate] = []

    for cand in candidates:
        if cand.item_id in seen_ids:
            continue
        seen_ids.add(cand.item_id)
        label = int(item_labels.get(cand.item_id, 0))
        if label > 0:
            positives.append((cand, label))
        else:
            negatives.append(cand)

    if max_negatives is None or len(negatives) <= max_negatives:
        selected_negs = negatives
    elif max_negatives == 0:
        selected_negs = []
    else:
        n_hard = min(round(max_negatives * hard_negative_fraction), len(negatives))
        hard_negs = negatives[:n_hard]
        remaining_negs = negatives[n_hard:]
        n_rand = min(max_negatives - len(hard_negs), len(remaining_negs))
        if n_rand > 0:
            generator = rng if rng is not None else np.random.default_rng(42)
            chosen_idx = generator.choice(len(remaining_negs), size=n_rand, replace=False)
            # Sort indices so selected candidates preserve original rank progression.
            rand_negs = [remaining_negs[int(i)] for i in sorted(chosen_idx)]
        else:
            rand_negs = []
        selected_negs = hard_negs + rand_negs

    combined: list[tuple[int, MergedCandidate, int]] = []
    orig_pos = {cand.item_id: idx for idx, cand in enumerate(candidates)}
    for cand, lbl in positives:
        combined.append((orig_pos[cand.item_id], cand, lbl))
    for cand in selected_negs:
        combined.append((orig_pos[cand.item_id], cand, 0))

    combined.sort(key=lambda entry: entry[0])
    out_cands = [entry[1] for entry in combined]
    out_labels = [entry[2] for entry in combined]
    return out_cands, out_labels
