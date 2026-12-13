from __future__ import annotations

from dataclasses import dataclass, field

VALID_LABEL_POLICIES: frozenset[str] = frozenset(
    {"graded_rating", "binary_positive", "binary_interaction"}
)


@dataclass(frozen=True)
class RankingDatasetConfig:
    """Configuration for leakage-safe ranking dataset construction."""

    candidate_pool_size: int = 200
    train_base_fraction: float = 0.75
    label_policy: str = "graded_rating"
    min_positive_rating: float = 3.0
    max_negatives_per_group: int = 60
    hard_negative_fraction: float = 0.5
    drop_zero_positive_groups_in_train: bool = True
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.candidate_pool_size <= 0:
            raise ValueError("candidate_pool_size must be > 0")
        if not 0.1 < self.train_base_fraction < 0.95:
            raise ValueError("train_base_fraction must be in (0.1, 0.95)")
        if self.label_policy not in VALID_LABEL_POLICIES:
            raise ValueError(
                f"Unsupported label_policy '{self.label_policy}'. "
                f"Expected one of {sorted(VALID_LABEL_POLICIES)}"
            )
        if self.max_negatives_per_group < 0:
            raise ValueError("max_negatives_per_group must be >= 0")
        if not 0.0 <= self.hard_negative_fraction <= 1.0:
            raise ValueError("hard_negative_fraction must be in [0.0, 1.0]")


@dataclass(frozen=True)
class HistGBDTRankerConfig:
    """Hyperparameters for histogram gradient boosted decision tree ranker."""

    max_iter: int = 200
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    max_depth: int | None = 6
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    early_stopping: bool = True
    validation_fraction: float = 0.15
    n_iter_no_change: int = 15
    random_state: int = 42


@dataclass(frozen=True)
class NeuralLTRConfig:
    """Hyperparameters for group-aware PyTorch Listwise/Pairwise LTR ranker."""

    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    batch_groups: int = 32
    loss_type: str = "pairwise_ndcg"  # "pairwise_ndcg" | "listnet"
    early_stopping_patience: int = 5
    random_state: int = 42


@dataclass(frozen=True)
class WeightedLinearConfig:
    """Transparent configurable weights for Simple Weighted Feature Ranking baseline."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "fusion_score": 1.0,
            "pop_inv_rank": 0.4,
            "cb_inv_rank": 0.8,
            "iicf_inv_rank": 0.3,
            "als_inv_rank": 0.2,
            "ui_category_match": 0.35,
            "ui_content_profile_sim": 0.5,
            "source_count": 0.2,
        }
    )
