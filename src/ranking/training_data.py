from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.candidate_generation.schemas import MergedCandidate
from src.ranking.config import RankingDatasetConfig
from src.ranking.feature_schema import FEATURE_INDEX, FEATURE_NAMES
from src.ranking.label_builder import label_user_target_items
from src.ranking.negative_sampling import sample_group_candidates


@dataclass
class RankingDataset:
    """Grouped Learning-to-Rank dataset with contiguous user query groups."""

    X: np.ndarray  # shape (n_rows, n_features), float32
    y: np.ndarray  # shape (n_rows,), int32 relevance labels
    groups: np.ndarray  # shape (n_groups,), int32 candidate counts per user
    user_ids: np.ndarray  # shape (n_groups,), int64 unique ordered user IDs
    item_ids: np.ndarray  # shape (n_rows,), int64 candidate item IDs aligned with X
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2D, got {self.X.shape}")
        if self.X.shape[0] != len(self.y) or self.X.shape[0] != len(self.item_ids):
            raise ValueError("Row mismatch between X, y, and item_ids")
        if int(self.groups.sum()) != self.X.shape[0]:
            raise ValueError(
                f"Sum of groups ({int(self.groups.sum())}) != X rows ({self.X.shape[0]})"
            )
        if len(self.groups) != len(self.user_ids):
            raise ValueError("Length mismatch between groups and user_ids")
        if self.X.shape[1] != len(self.feature_names):
            raise ValueError("Column mismatch between X and feature_names")

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_positives(self) -> int:
        return int(np.count_nonzero(self.y > 0))

    def group_slices(self) -> list[tuple[int, int, int]]:
        """Yield (user_id, start_row, end_row) for each contiguous user group."""
        slices: list[tuple[int, int, int]] = []
        offset = 0
        for uid, size in zip(self.user_ids.tolist(), self.groups.tolist(), strict=True):
            slices.append((int(uid), offset, offset + int(size)))
            offset += int(size)
        return slices

    def column(self, name: str) -> np.ndarray:
        """Return feature column vector by canonical schema name."""
        idx = FEATURE_INDEX[name]
        return self.X[:, idx]

    def save(self, output_dir: Path) -> None:
        """Persist dataset arrays and schema metadata cleanly."""
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "dataset.npz",
            X=self.X.astype(np.float32, copy=False),
            y=self.y.astype(np.int32, copy=False),
            groups=self.groups.astype(np.int32, copy=False),
            user_ids=self.user_ids.astype(np.int64, copy=False),
            item_ids=self.item_ids.astype(np.int64, copy=False),
        )
        meta = {
            "n_rows": self.n_rows,
            "n_groups": self.n_groups,
            "n_positives": self.n_positives,
            "feature_names": list(self.feature_names),
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: Path) -> RankingDataset:
        """Load a persisted RankingDataset artifact."""
        npz_path = input_dir / "dataset.npz"
        meta_path = input_dir / "metadata.json"
        if not npz_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Missing ranking dataset artifact in {input_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as arrays:
            return cls(
                X=arrays["X"].astype(np.float32, copy=False),
                y=arrays["y"].astype(np.int32, copy=False),
                groups=arrays["groups"].astype(np.int32, copy=False),
                user_ids=arrays["user_ids"].astype(np.int64, copy=False),
                item_ids=arrays["item_ids"].astype(np.int64, copy=False),
                feature_names=tuple(meta["feature_names"]),
            )


def build_ranking_dataset(
    *,
    candidates_by_user: dict[int, list[MergedCandidate]],
    target_rows_by_user: dict[int, list[dict[str, object]]],
    feature_extractor,
    histories_by_user: dict[int, list[dict[str, object]]] | None = None,
    config: RankingDatasetConfig | None = None,
    is_training: bool = True,
) -> RankingDataset:
    """Assemble a grouped, leakage-safe RankingDataset from candidates and target rows."""
    cfg = config or RankingDatasetConfig()
    rng = np.random.default_rng(cfg.random_state)

    feature_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    group_sizes: list[int] = []
    group_uids: list[int] = []
    item_id_blocks: list[np.ndarray] = []

    for uid in sorted(candidates_by_user):
        raw_cands = candidates_by_user[uid]
        if not raw_cands:
            continue

        item_labels = label_user_target_items(
            target_rows_by_user.get(uid, []),
            policy=cfg.label_policy,
            min_positive_rating=cfg.min_positive_rating,
        )

        if is_training:
            sampled_cands, labels = sample_group_candidates(
                raw_cands,
                item_labels,
                max_negatives=cfg.max_negatives_per_group,
                hard_negative_fraction=cfg.hard_negative_fraction,
                rng=rng,
            )
            if cfg.drop_zero_positive_groups_in_train and not any(lbl > 0 for lbl in labels):
                continue
        else:
            # Evaluation preserves the entire candidate pool in original order.
            seen_eval: set[int] = set()
            sampled_cands = []
            labels = []
            for cand in raw_cands:
                if cand.item_id in seen_eval:
                    continue
                seen_eval.add(cand.item_id)
                sampled_cands.append(cand)
                labels.append(int(item_labels.get(cand.item_id, 0)))

        if not sampled_cands:
            continue

        user_hist = histories_by_user.get(uid) if histories_by_user is not None else None
        feats = feature_extractor.extract_for_user(
            user_id=uid,
            candidates=sampled_cands,
            history=user_hist,
        )
        feature_blocks.append(feats)
        label_blocks.append(np.asarray(labels, dtype=np.int32))
        item_id_blocks.append(
            np.asarray([cand.item_id for cand in sampled_cands], dtype=np.int64)
        )
        group_sizes.append(len(sampled_cands))
        group_uids.append(int(uid))

    if not feature_blocks:
        return RankingDataset(
            X=np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            y=np.empty(0, dtype=np.int32),
            groups=np.empty(0, dtype=np.int32),
            user_ids=np.empty(0, dtype=np.int64),
            item_ids=np.empty(0, dtype=np.int64),
        )

    return RankingDataset(
        X=np.vstack(feature_blocks).astype(np.float32, copy=False),
        y=np.concatenate(label_blocks).astype(np.int32, copy=False),
        groups=np.asarray(group_sizes, dtype=np.int32),
        user_ids=np.asarray(group_uids, dtype=np.int64),
        item_ids=np.concatenate(item_id_blocks).astype(np.int64, copy=False),
    )
