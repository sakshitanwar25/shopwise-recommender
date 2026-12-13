from __future__ import annotations

import json
import pickle
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.evaluation.metrics import ndcg_at_k
from src.ranking.config import (
    HistGBDTRankerConfig,
    NeuralLTRConfig,
    WeightedLinearConfig,
)
from src.ranking.feature_schema import (
    CATEGORICAL_FEATURE_NAMES,
    FEATURE_INDEX,
    FEATURE_NAMES,
)
from src.ranking.training_data import RankingDataset


class BaseRanker(ABC):
    """Unified interface for Phase 6 baseline and ML Learning-to-Rank models."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name
        self.fit_duration_seconds: float = 0.0

    @abstractmethod
    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> BaseRanker:
        """Fit ranking model strictly on training groups (optional val for early stopping)."""

    @abstractmethod
    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict 1D relevance scores aligned with rows of X."""

    def feature_importances(
        self,
        val_dataset: RankingDataset | None = None,
    ) -> dict[str, float] | None:
        """Return optional feature-importance mapping across FEATURE_NAMES."""
        del val_dataset
        return None

    def save(self, output_dir: Path) -> None:
        """Persist trained ranker artifact and metadata."""
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "model.pkl").open("wb") as fh:
            pickle.dump(self, fh)
        meta = {
            "ranker_class": type(self).__name__,
            "name": self.name,
            "fit_duration_seconds": self.fit_duration_seconds,
            "feature_names": list(FEATURE_NAMES),
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, input_dir: Path) -> BaseRanker:
        """Load a persisted BaseRanker artifact."""
        model_path = input_dir / "model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing ranker artifact: {model_path}")
        with model_path.open("rb") as fh:
            loaded = pickle.load(fh)
        if not isinstance(loaded, BaseRanker):
            raise TypeError(f"Expected BaseRanker in {model_path}, got {type(loaded)}")
        return loaded


class Phase5FusionRanker(BaseRanker):
    """Baseline 1: Orders candidates directly by Phase 5 merged fusion_score."""

    def __init__(self, name: str = "phase5_fusion") -> None:
        super().__init__(name=name)

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> Phase5FusionRanker:
        del train_dataset, val_dataset
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        return np.nan_to_num(
            X[:, FEATURE_INDEX["fusion_score"]].astype(np.float32, copy=True),
            nan=-1e9,
        )


class PopularityBaselineRanker(BaseRanker):
    """Baseline 2: Orders candidate pool strictly by historical popularity."""

    def __init__(self, name: str = "popularity_ranker") -> None:
        super().__init__(name=name)

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> PopularityBaselineRanker:
        del train_dataset, val_dataset
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        raw_pop = np.nan_to_num(X[:, FEATURE_INDEX["pop_raw_score"]], nan=0.0)
        hist_pop = np.nan_to_num(
            X[:, FEATURE_INDEX["item_train_popularity_score"]], nan=0.0
        )
        return np.maximum(raw_pop, hist_pop).astype(np.float32, copy=False)


class WeightedLinearRanker(BaseRanker):
    """Baseline 3: Configurable linear weighted combination over candidate features."""

    def __init__(
        self,
        config: WeightedLinearConfig | None = None,
        *,
        name: str = "weighted_linear",
    ) -> None:
        super().__init__(name=name)
        self.config = config or WeightedLinearConfig()

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> WeightedLinearRanker:
        del train_dataset, val_dataset
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        scores = np.zeros(X.shape[0], dtype=np.float32)
        for feat_name, weight in self.config.weights.items():
            if feat_name in FEATURE_INDEX:
                col = np.nan_to_num(
                    X[:, FEATURE_INDEX[feat_name]],
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                scores += np.float32(weight) * col
        return scores

    def feature_importances(
        self,
        val_dataset: RankingDataset | None = None,
    ) -> dict[str, float]:
        del val_dataset
        return {name: abs(float(w)) for name, w in self.config.weights.items()}


class LogisticPointwiseRanker(BaseRanker):
    """Pointwise L2-regularized Logistic Regression ranking baseline."""

    def __init__(
        self,
        *,
        c_reg: float = 1.0,
        random_state: int = 42,
        name: str = "logistic_pointwise",
    ) -> None:
        super().__init__(name=name)
        self.c_reg = c_reg
        self.random_state = random_state
        self.pipeline: Pipeline | None = None

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> LogisticPointwiseRanker:
        del val_dataset
        if train_dataset.n_rows == 0:
            raise ValueError("Cannot train LogisticPointwiseRanker on empty dataset")
        t0 = time.perf_counter()
        y_bin = (train_dataset.y > 0).astype(np.int32)
        if np.unique(y_bin).size < 2:
            raise ValueError("Training labels must contain both positives and negatives")

        sample_weight = (1.0 + train_dataset.y.astype(np.float32))
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=self.c_reg,
                        max_iter=500,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.pipeline.fit(train_dataset.X, y_bin, clf__sample_weight=sample_weight)
        self.fit_duration_seconds = time.perf_counter() - t0
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if self.pipeline is None:
            raise RuntimeError("LogisticPointwiseRanker must be fitted before predict")
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        probs = self.pipeline.predict_proba(X)[:, 1]
        return probs.astype(np.float32, copy=False)

    def feature_importances(
        self,
        val_dataset: RankingDataset | None = None,
    ) -> dict[str, float] | None:
        del val_dataset
        if self.pipeline is None:
            return None
        coefs = np.abs(self.pipeline.named_steps["clf"].coef_[0])
        return {name: float(val) for name, val in zip(FEATURE_NAMES, coefs, strict=True)}


class HistGBDTRanker(BaseRanker):
    """Histogram Gradient Boosted Decision Tree ranker (LightGBM-style GBDT)."""

    def __init__(
        self,
        config: HistGBDTRankerConfig | None = None,
        *,
        name: str = "hist_gbdt",
    ) -> None:
        super().__init__(name=name)
        self.config = config or HistGBDTRankerConfig()
        self.model: HistGradientBoostingClassifier | None = None
        self._all_nan_cols: list[int] = []

    def _prepare_matrix(self, X: np.ndarray) -> np.ndarray:
        if not self._all_nan_cols:
            return X
        out = X.astype(np.float32, copy=True)
        for col in self._all_nan_cols:
            out[:, col] = 0.0
        return out

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> HistGBDTRanker:
        del val_dataset
        if train_dataset.n_rows == 0:
            raise ValueError("Cannot train HistGBDTRanker on empty dataset")
        t0 = time.perf_counter()
        y_bin = (train_dataset.y > 0).astype(np.int32)
        if np.unique(y_bin).size < 2:
            raise ValueError("Training labels must contain both positives and negatives")

        # scikit-learn 1.9 HistGBDT binning crashes if a non-categorical column is 100% NaN.
        self._all_nan_cols = [
            col
            for col in range(train_dataset.X.shape[1])
            if not np.any(np.isfinite(train_dataset.X[:, col]))
        ]
        X_clean = self._prepare_matrix(train_dataset.X)

        sample_weight = 1.0 + 0.5 * train_dataset.y.astype(np.float32)
        cat_mask = [name in CATEGORICAL_FEATURE_NAMES for name in FEATURE_NAMES]

        self.model = HistGradientBoostingClassifier(
            max_iter=self.config.max_iter,
            learning_rate=self.config.learning_rate,
            max_leaf_nodes=self.config.max_leaf_nodes,
            max_depth=self.config.max_depth,
            min_samples_leaf=self.config.min_samples_leaf,
            l2_regularization=self.config.l2_regularization,
            categorical_features=cat_mask,
            early_stopping=self.config.early_stopping,
            validation_fraction=self.config.validation_fraction,
            n_iter_no_change=self.config.n_iter_no_change,
            random_state=self.config.random_state,
        )
        self.model.fit(X_clean, y_bin, sample_weight=sample_weight)
        self.fit_duration_seconds = time.perf_counter() - t0
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if self.model is None:
            raise RuntimeError("HistGBDTRanker must be fitted before predict")
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        probs = self.model.predict_proba(self._prepare_matrix(X))[:, 1]
        return probs.astype(np.float32, copy=False)

    def feature_importances(
        self,
        val_dataset: RankingDataset | None = None,
    ) -> dict[str, float] | None:
        if self.model is None or val_dataset is None or val_dataset.n_rows == 0:
            return None
        # Bounded permutation sample on validation groups to keep evaluation fast
        n_sample = min(val_dataset.n_rows, 25_000)
        y_bin = (val_dataset.y[:n_sample] > 0).astype(np.int32)
        perm = permutation_importance(
            self.model,
            self._prepare_matrix(val_dataset.X[:n_sample]),
            y_bin,
            n_repeats=3,
            random_state=self.config.random_state,
            scoring="roc_auc",
        )
        return {
            name: float(val)
            for name, val in zip(FEATURE_NAMES, perm.importances_mean, strict=True)
        }


class _MLPScoreNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: Sequence[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralLTRRanker(BaseRanker):
    """Group-aware PyTorch Pairwise-NDCG / ListNet Learning-to-Rank model."""

    def __init__(
        self,
        config: NeuralLTRConfig | None = None,
        *,
        name: str = "neural_ltr",
    ) -> None:
        super().__init__(name=name)
        self.config = config or NeuralLTRConfig()
        self._medians: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None
        self._net: _MLPScoreNet | None = None
        self.best_epoch: int = 0
        self.best_val_ndcg10: float = 0.0
        self.loss_history: list[float] = []

    def _fit_preprocessor(self, X: np.ndarray) -> np.ndarray:
        medians = np.zeros(X.shape[1], dtype=np.float32)
        for col in range(X.shape[1]):
            col_vals = X[:, col]
            finite = col_vals[np.isfinite(col_vals)]
            if finite.size > 0:
                medians[col] = float(np.median(finite))
        self._medians = medians
        filled = self._impute(X)
        self._means = np.mean(filled, axis=0).astype(np.float32)
        self._stds = np.std(filled, axis=0).astype(np.float32)
        self._stds = np.where(self._stds > 1e-6, self._stds, 1.0)
        return ((filled - self._means) / self._stds).astype(np.float32)

    def _impute(self, X: np.ndarray) -> np.ndarray:
        assert self._medians is not None
        out = X.astype(np.float32, copy=True)
        nan_mask = ~np.isfinite(out)
        if np.any(nan_mask):
            cols = np.where(nan_mask)[1]
            out[nan_mask] = self._medians[cols]
        return out

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self._means is not None and self._stds is not None
        filled = self._impute(X)
        return ((filled - self._means) / self._stds).astype(np.float32)

    @staticmethod
    def _group_ndcg10(dataset: RankingDataset, preds: np.ndarray) -> float:
        total = 0.0
        counted = 0
        for _, start, end in dataset.group_slices():
            y_grp = dataset.y[start:end]
            rel_items = {
                int(dataset.item_ids[idx])
                for idx in range(start, end)
                if y_grp[idx - start] > 0
            }
            if not rel_items:
                continue
            grp_scores = preds[start:end]
            grp_ids = dataset.item_ids[start:end]
            order = np.lexsort((grp_ids, -grp_scores))
            ranked_ids = [int(grp_ids[i]) for i in order[:10]]
            total += ndcg_at_k(ranked_ids, rel_items, 10)
            counted += 1
        return total / counted if counted > 0 else 0.0

    def _pairwise_ndcg_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        pos_mask = labels > 0
        neg_mask = labels == 0
        if not torch.any(pos_mask) or not torch.any(neg_mask):
            return scores.sum() * 0.0

        pos_scores = scores[pos_mask]
        pos_labels = labels[pos_mask]
        neg_scores = scores[neg_mask]

        # Diff matrix: shape (n_pos, n_neg)
        diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
        # Weight pairs by graded gain (2^rel - 1) so higher-rated items prioritize top rank
        gains = (torch.pow(2.0, pos_labels) - 1.0).unsqueeze(1)
        loss_mat = gains * torch.nn.functional.softplus(-diff)
        return loss_mat.mean()

    def _listnet_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if torch.sum(labels) <= 0:
            return scores.sum() * 0.0
        target_probs = torch.softmax(labels, dim=0)
        log_pred_probs = torch.log_softmax(scores, dim=0)
        return -(target_probs * log_pred_probs).sum()

    def fit(
        self,
        train_dataset: RankingDataset,
        val_dataset: RankingDataset | None = None,
    ) -> NeuralLTRRanker:
        if train_dataset.n_rows == 0 or train_dataset.n_groups == 0:
            raise ValueError("Cannot train NeuralLTRRanker on empty dataset")

        t0 = time.perf_counter()
        torch.manual_seed(self.config.random_state)
        rng = np.random.default_rng(self.config.random_state)

        X_train = self._fit_preprocessor(train_dataset.X)
        X_val = self._transform(val_dataset.X) if val_dataset is not None else None

        net = _MLPScoreNet(
            in_dim=X_train.shape[1],
            hidden_dims=self.config.hidden_dims,
            dropout=self.config.dropout,
        )
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        train_slices = train_dataset.group_slices()
        x_tensor = torch.from_numpy(X_train)
        y_tensor = torch.from_numpy(train_dataset.y.astype(np.float32))

        best_state: dict[str, torch.Tensor] | None = None
        best_val = -1.0
        no_improve = 0
        self.loss_history = []

        for epoch in range(1, self.config.epochs + 1):
            net.train()
            perm = rng.permutation(len(train_slices))
            epoch_losses: list[float] = []

            for b_start in range(0, len(perm), self.config.batch_groups):
                batch_idx = perm[b_start : b_start + self.config.batch_groups]
                optimizer.zero_grad()
                batch_loss = torch.tensor(0.0)
                active_groups = 0

                for g_i in batch_idx:
                    _, s, e = train_slices[int(g_i)]
                    g_scores = net(x_tensor[s:e])
                    g_labels = y_tensor[s:e]
                    if self.config.loss_type == "listnet":
                        g_loss = self._listnet_loss(g_scores, g_labels)
                    else:
                        g_loss = self._pairwise_ndcg_loss(g_scores, g_labels)
                    if g_loss.requires_grad:
                        batch_loss = batch_loss + g_loss
                        active_groups += 1

                if active_groups > 0:
                    (batch_loss / active_groups).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
                    optimizer.step()
                    epoch_losses.append(float((batch_loss / active_groups).item()))

            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            self.loss_history.append(mean_loss)

            if val_dataset is not None and X_val is not None:
                net.eval()
                with torch.no_grad():
                    val_preds = net(torch.from_numpy(X_val)).numpy()
                val_ndcg = self._group_ndcg10(val_dataset, val_preds)
                if val_ndcg > best_val + 1e-6:
                    best_val = val_ndcg
                    self.best_epoch = epoch
                    self.best_val_ndcg10 = val_ndcg
                    best_state = {
                        k: v.detach().clone() for k, v in net.state_dict().items()
                    }
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.config.early_stopping_patience:
                        break
            else:
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                self.best_epoch = epoch

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._net = net
        self.fit_duration_seconds = time.perf_counter() - t0
        return self

    def predict(
        self,
        X: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> np.ndarray:
        del groups
        if self._net is None:
            raise RuntimeError("NeuralLTRRanker must be fitted before predict")
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        X_norm = self._transform(X)
        self._net.eval()
        with torch.no_grad():
            scores = self._net(torch.from_numpy(X_norm)).numpy()
        return scores.astype(np.float32, copy=False)

    def feature_importances(
        self,
        val_dataset: RankingDataset | None = None,
    ) -> dict[str, float] | None:
        if self._net is None or val_dataset is None or val_dataset.n_rows == 0:
            return None
        # Input-gradient saliency across validation candidates for interpretability
        X_norm = self._transform(val_dataset.X[: min(val_dataset.n_rows, 20_000)])
        x_t = torch.from_numpy(X_norm).requires_grad_(True)
        out = self._net(x_t).sum()
        out.backward()
        assert x_t.grad is not None
        grad_mag = x_t.grad.abs().mean(dim=0).numpy()
        return {
            name: float(val)
            for name, val in zip(FEATURE_NAMES, grad_mag, strict=True)
        }
