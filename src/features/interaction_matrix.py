from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import polars as pl
import scipy.sparse as sp

WeightingStrategy = Literal["binary", "positive_only", "confidence_weighted"]
VALID_WEIGHTING_STRATEGIES: tuple[WeightingStrategy, ...] = (
    "binary",
    "positive_only",
    "confidence_weighted",
)

DEFAULT_MIN_POSITIVE_RATING = 3.0

EVENT_BASE_WEIGHTS: dict[str, float] = {
    "view": 0.25,
    "like": 1.0,
    "save": 1.0,
    "cart": 1.5,
    "purchase": 2.0,
    "review": 1.0,
}


@dataclass(frozen=True)
class InteractionMatrixData:
    """Sparse user-item interaction matrix with deterministic ID mappings."""

    matrix: sp.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_to_index: dict[int, int]
    item_to_index: dict[int, int]
    weighting: WeightingStrategy
    min_positive_rating: float
    source_rows: int
    duplicate_pairs_collapsed: int

    METADATA_FILENAME: ClassVar[str] = "metadata.json"
    MATRIX_FILENAME: ClassVar[str] = "matrix.npz"
    USER_IDS_FILENAME: ClassVar[str] = "user_ids.npy"
    ITEM_IDS_FILENAME: ClassVar[str] = "item_ids.npy"

    @property
    def n_users(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def nnz(self) -> int:
        return int(self.matrix.nnz)

    @property
    def sparsity(self) -> float:
        total_cells = self.n_users * self.n_items
        if total_cells == 0:
            return 1.0
        return 1.0 - (self.nnz / total_cells)

    @property
    def active_users(self) -> int:
        row_nnz = np.diff(self.matrix.indptr)
        return int(np.count_nonzero(row_nnz))

    @property
    def active_items(self) -> int:
        col_counts = np.bincount(self.matrix.indices, minlength=self.n_items)
        return int(np.count_nonzero(col_counts))

    @property
    def memory_bytes(self) -> int:
        return int(
            self.matrix.data.nbytes
            + self.matrix.indices.nbytes
            + self.matrix.indptr.nbytes
            + self.user_ids.nbytes
            + self.item_ids.nbytes
        )

    def user_index(self, user_id: int) -> int | None:
        return self.user_to_index.get(int(user_id))

    def item_index(self, item_id: int) -> int | None:
        return self.item_to_index.get(int(item_id))

    def to_user_id(self, row_idx: int) -> int:
        return int(self.user_ids[row_idx])

    def to_item_id(self, col_idx: int) -> int:
        return int(self.item_ids[col_idx])

    def user_seen_indices(self, user_id: int) -> np.ndarray:
        row_idx = self.user_index(user_id)
        if row_idx is None:
            return np.empty(0, dtype=np.int32)
        start = int(self.matrix.indptr[row_idx])
        end = int(self.matrix.indptr[row_idx + 1])
        return self.matrix.indices[start:end]

    def user_seen_items(self, user_id: int) -> set[int]:
        indices = self.user_seen_indices(user_id)
        return {int(self.item_ids[idx]) for idx in indices}

    def summary(self) -> dict[str, int | float | str]:
        data = self.matrix.data
        return {
            "weighting": self.weighting,
            "min_positive_rating": self.min_positive_rating,
            "source_rows": self.source_rows,
            "duplicate_pairs_collapsed": self.duplicate_pairs_collapsed,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "active_users": self.active_users,
            "active_items": self.active_items,
            "nnz": self.nnz,
            "sparsity": self.sparsity,
            "min_weight": float(data.min()) if data.size else 0.0,
            "mean_weight": float(data.mean()) if data.size else 0.0,
            "max_weight": float(data.max()) if data.size else 0.0,
            "memory_mb": self.memory_bytes / (1024 * 1024),
        }

    def save(self, output_dir: Path) -> None:
        """Persist sparse matrix, deterministic ID arrays, and metadata."""
        output_dir.mkdir(parents=True, exist_ok=True)
        sp.save_npz(output_dir / self.MATRIX_FILENAME, self.matrix)
        np.save(output_dir / self.USER_IDS_FILENAME, self.user_ids)
        np.save(output_dir / self.ITEM_IDS_FILENAME, self.item_ids)

        metadata = {
            "weighting": self.weighting,
            "min_positive_rating": self.min_positive_rating,
            "source_rows": self.source_rows,
            "duplicate_pairs_collapsed": self.duplicate_pairs_collapsed,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "active_users": self.active_users,
            "active_items": self.active_items,
            "nnz": self.nnz,
            "sparsity": self.sparsity,
        }
        (output_dir / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: Path) -> InteractionMatrixData:
        """Load a previously saved sparse interaction matrix and ID mappings."""
        matrix_path = input_dir / cls.MATRIX_FILENAME
        users_path = input_dir / cls.USER_IDS_FILENAME
        items_path = input_dir / cls.ITEM_IDS_FILENAME
        meta_path = input_dir / cls.METADATA_FILENAME

        for path in (matrix_path, users_path, items_path, meta_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing interaction matrix artifact: {path}")

        matrix = sp.load_npz(matrix_path).tocsr()
        matrix.sort_indices()
        user_ids = np.load(users_path).astype(np.int64, copy=False)
        item_ids = np.load(items_path).astype(np.int64, copy=False)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        if matrix.shape != (len(user_ids), len(item_ids)):
            raise ValueError(
                f"Shape mismatch: matrix {matrix.shape} vs "
                f"({len(user_ids)}, {len(item_ids)})"
            )

        user_to_index = {int(uid): idx for idx, uid in enumerate(user_ids)}
        item_to_index = {int(iid): idx for idx, iid in enumerate(item_ids)}

        return cls(
            matrix=matrix,
            user_ids=user_ids,
            item_ids=item_ids,
            user_to_index=user_to_index,
            item_to_index=item_to_index,
            weighting=metadata["weighting"],
            min_positive_rating=float(metadata["min_positive_rating"]),
            source_rows=int(metadata["source_rows"]),
            duplicate_pairs_collapsed=int(metadata["duplicate_pairs_collapsed"]),
        )


def compute_interaction_weight(
    rating: float | None,
    event_type: str | None = "review",
    weighting: WeightingStrategy = "confidence_weighted",
    min_positive_rating: float = DEFAULT_MIN_POSITIVE_RATING,
) -> float:
    """Compute a single interaction's implicit feedback weight."""
    if weighting not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unsupported weighting strategy: {weighting!r}. "
            f"Expected one of {VALID_WEIGHTING_STRATEGIES}."
        )

    if weighting == "binary":
        return 1.0

    if weighting == "positive_only":
        if rating is None:
            return 1.0
        return 1.0 if float(rating) >= min_positive_rating else 0.0

    # confidence_weighted
    if rating is None:
        normalized_event = str(event_type or "review").strip().lower()
        return EVENT_BASE_WEIGHTS.get(normalized_event, 1.0)

    numeric_rating = float(rating)
    if numeric_rating < min_positive_rating:
        return 0.0
    if numeric_rating >= 4.0:
        return 2.0
    return 0.5


def _coerce_dataframe(
    interactions: pl.DataFrame | Iterable[Mapping[str, object]],
) -> pl.DataFrame:
    if isinstance(interactions, pl.DataFrame):
        return interactions

    rows = list(interactions)
    if not rows:
        return pl.DataFrame(
            schema={
                "user_id": pl.Int64,
                "item_id": pl.Int64,
                "rating": pl.Float64,
                "event_type": pl.String,
            }
        )

    return pl.DataFrame(rows)


def _weight_expression(
    df: pl.DataFrame,
    weighting: WeightingStrategy,
    min_positive_rating: float,
) -> pl.Expr:
    if weighting == "binary":
        return pl.lit(1.0, dtype=pl.Float32)

    has_rating = "rating" in df.columns
    has_event_type = "event_type" in df.columns

    if weighting == "positive_only":
        if not has_rating:
            return pl.lit(1.0, dtype=pl.Float32)
        return (
            pl.when(
                pl.col("rating").is_null()
                | (pl.col("rating").cast(pl.Float64) >= min_positive_rating)
            )
            .then(pl.lit(1.0, dtype=pl.Float32))
            .otherwise(pl.lit(0.0, dtype=pl.Float32))
        )

    # confidence_weighted
    fallback_weight: pl.Expr = pl.lit(1.0, dtype=pl.Float32)
    if has_event_type:
        normalized_event = (
            pl.col("event_type").cast(pl.String).str.strip_chars().str.to_lowercase()
        )
        fallback_weight = (
            pl.when(normalized_event == "view")
            .then(pl.lit(EVENT_BASE_WEIGHTS["view"], dtype=pl.Float32))
            .when(normalized_event.is_in(["like", "save"]))
            .then(pl.lit(EVENT_BASE_WEIGHTS["like"], dtype=pl.Float32))
            .when(normalized_event == "cart")
            .then(pl.lit(EVENT_BASE_WEIGHTS["cart"], dtype=pl.Float32))
            .when(normalized_event == "purchase")
            .then(pl.lit(EVENT_BASE_WEIGHTS["purchase"], dtype=pl.Float32))
            .otherwise(pl.lit(1.0, dtype=pl.Float32))
        )

    if not has_rating:
        return fallback_weight

    rating_col = pl.col("rating").cast(pl.Float64)
    return (
        pl.when(rating_col.is_null())
        .then(fallback_weight)
        .when(rating_col >= 4.0)
        .then(pl.lit(2.0, dtype=pl.Float32))
        .when(rating_col >= min_positive_rating)
        .then(pl.lit(0.5, dtype=pl.Float32))
        .otherwise(pl.lit(0.0, dtype=pl.Float32))
    )


def build_interaction_matrix(
    interactions: pl.DataFrame | Iterable[Mapping[str, object]],
    weighting: WeightingStrategy = "confidence_weighted",
    min_positive_rating: float = DEFAULT_MIN_POSITIVE_RATING,
    drop_inactive: bool = False,
) -> InteractionMatrixData:
    """
    Build a sparse CSR user-item interaction matrix from training interactions.

    Notes on data integrity and duplicate handling:
    - If a `split` column is present, only rows with `split == 'train'` are allowed;
      validation or test rows raise a ValueError to prevent leakage.
    - Duplicate `(user_id, item_id)` interactions are collapsed consistently:
      `max` for `binary` and `positive_only` (capped at 1.0), and `sum` for
      `confidence_weighted` (accumulating positive preference strength).
    - Zero-weight entries (e.g., negative ratings < `min_positive_rating` under
      `positive_only` and `confidence_weighted`) are removed via `eliminate_zeros()`.
    """
    if weighting not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unsupported weighting strategy: {weighting!r}. "
            f"Expected one of {VALID_WEIGHTING_STRATEGIES}."
        )

    df = _coerce_dataframe(interactions)
    if df.is_empty():
        raise ValueError("Cannot build interaction matrix from empty interactions.")

    required = {"user_id", "item_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "split" in df.columns:
        non_train = df.filter(pl.col("split").cast(pl.String) != "train").height
        if non_train > 0:
            raise ValueError(
                f"Detected {non_train} non-train rows in interaction matrix input. "
                "Only training interactions may be used."
            )

    null_ids = df.filter(
        pl.col("user_id").is_null() | pl.col("item_id").is_null()
    ).height
    if null_ids > 0:
        raise ValueError(f"Found {null_ids} rows with null user_id or item_id.")

    source_rows = df.height

    weighted = df.with_columns(
        [
            pl.col("user_id").cast(pl.Int64),
            pl.col("item_id").cast(pl.Int64),
            _weight_expression(df, weighting, min_positive_rating).alias("weight"),
        ]
    )

    agg_expr = (
        pl.col("weight").sum().alias("weight")
        if weighting == "confidence_weighted"
        else pl.col("weight").max().alias("weight")
    )

    grouped = (
        weighted.group_by(["user_id", "item_id"])
        .agg(agg_expr)
        .sort(["user_id", "item_id"])
    )

    duplicate_pairs_collapsed = source_rows - grouped.height

    nonzero = grouped.filter(pl.col("weight") > 0.0)

    if drop_inactive:
        user_ids = (
            nonzero.select("user_id")
            .unique()
            .sort("user_id")["user_id"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        item_ids = (
            nonzero.select("item_id")
            .unique()
            .sort("item_id")["item_id"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )
    else:
        user_ids = (
            grouped.select("user_id")
            .unique()
            .sort("user_id")["user_id"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        item_ids = (
            grouped.select("item_id")
            .unique()
            .sort("item_id")["item_id"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )

    # Because user_ids and item_ids are sorted unique int64 arrays,
    # np.searchsorted maps millions of IDs in vectorized C without Python dict loops.
    nz_users = nonzero["user_id"].to_numpy().astype(np.int64, copy=False)
    nz_items = nonzero["item_id"].to_numpy().astype(np.int64, copy=False)
    nz_weights = nonzero["weight"].to_numpy().astype(np.float32, copy=False)

    row_indices = np.searchsorted(user_ids, nz_users)
    col_indices = np.searchsorted(item_ids, nz_items)

    matrix = sp.csr_matrix(
        (nz_weights, (row_indices, col_indices)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )
    matrix.eliminate_zeros()
    matrix.sort_indices()

    user_to_index = {int(uid): idx for idx, uid in enumerate(user_ids)}
    item_to_index = {int(iid): idx for idx, iid in enumerate(item_ids)}

    return InteractionMatrixData(
        matrix=matrix,
        user_ids=user_ids,
        item_ids=item_ids,
        user_to_index=user_to_index,
        item_to_index=item_to_index,
        weighting=weighting,
        min_positive_rating=min_positive_rating,
        source_rows=source_rows,
        duplicate_pairs_collapsed=duplicate_pairs_collapsed,
    )
