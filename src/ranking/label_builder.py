from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.ranking.config import VALID_LABEL_POLICIES


def build_relevance_label(
    rating: object,
    *,
    policy: str = "graded_rating",
    min_positive_rating: float = 3.0,
) -> int:
    """Convert an observed target interaction rating into a non-negative integer label.

    Policies:
    - ``graded_rating``: rating >= 4.5 -> 3; >= 3.5 -> 2; >= min_positive_rating -> 1; else 0.
      If rating is None, returns 1 (implicit positive observation).
    - ``binary_positive``: 1 if rating is None or float(rating) >= min_positive_rating else 0.
    - ``binary_interaction``: 1 for any observed target interaction (aligns with evaluator held-out sets).
    """
    if policy not in VALID_LABEL_POLICIES:
        raise ValueError(
            f"Unsupported label policy '{policy}'. "
            f"Expected one of {sorted(VALID_LABEL_POLICIES)}"
        )

    if policy == "binary_interaction":
        return 1

    if rating is None:
        return 1

    val = float(rating)
    if policy == "binary_positive":
        return 1 if val >= min_positive_rating else 0

    # graded_rating
    if val >= 4.5:
        return 3
    if val >= 3.5:
        return 2
    if val >= min_positive_rating:
        return 1
    return 0


def label_user_target_items(
    target_rows: Sequence[Mapping[str, object]],
    *,
    policy: str = "graded_rating",
    min_positive_rating: float = 3.0,
) -> dict[int, int]:
    """Aggregate maximum relevance label per item within one user's target window."""
    labels: dict[int, int] = {}
    for row in target_rows:
        item_id = int(row["item_id"])
        grade = build_relevance_label(
            row.get("rating"),
            policy=policy,
            min_positive_rating=min_positive_rating,
        )
        if item_id not in labels or grade > labels[item_id]:
            labels[item_id] = grade
    return labels
