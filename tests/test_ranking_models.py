from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ranking import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    N_FEATURES,
    BaseRanker,
    HistGBDTRanker,
    HistGBDTRankerConfig,
    LogisticPointwiseRanker,
    NeuralLTRConfig,
    NeuralLTRRanker,
    Phase5FusionRanker,
    PopularityBaselineRanker,
    RankingDataset,
    WeightedLinearRanker,
)


def _synthetic_ranking_dataset(n_groups: int = 24, group_size: int = 8) -> RankingDataset:
    rng = np.random.default_rng(42)
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    item_list: list[np.ndarray] = []
    groups = np.full(n_groups, group_size, dtype=np.int32)
    user_ids = np.arange(1, n_groups + 1, dtype=np.int64)

    for g in range(n_groups):
        X_g = rng.normal(0.0, 0.2, size=(group_size, N_FEATURES)).astype(np.float32)
        y_g = np.zeros(group_size, dtype=np.int32)
        # Positive item is positioned at index 1 or 2 with strong CB & affinity features
        pos_idx = (g % 2) + 1
        y_g[pos_idx] = 3
        X_g[:, FEATURE_INDEX["fusion_score"]] = np.linspace(0.9, 0.2, group_size)
        X_g[:, FEATURE_INDEX["pop_raw_score"]] = np.linspace(100.0, 10.0, group_size)
        X_g[:, FEATURE_INDEX["item_category_id"]] = float((g % 5) + 1)
        X_g[pos_idx, FEATURE_INDEX["cb_inv_rank"]] = 1.0
        X_g[pos_idx, FEATURE_INDEX["ui_category_match"]] = 1.0
        X_g[pos_idx, FEATURE_INDEX["ui_content_profile_sim"]] = 0.95
        # Inject realistic NaN values into price/recency columns
        X_g[0, FEATURE_INDEX["item_log_price"]] = np.nan
        X_g[pos_idx, FEATURE_INDEX["item_train_recency_days"]] = np.nan

        X_list.append(X_g)
        y_list.append(y_g)
        item_list.append(np.arange(100 + g * 10, 100 + g * 10 + group_size, dtype=np.int64))

    return RankingDataset(
        X=np.vstack(X_list),
        y=np.concatenate(y_list),
        groups=groups,
        user_ids=user_ids,
        item_ids=np.concatenate(item_list),
        feature_names=FEATURE_NAMES,
    )


def test_baseline_and_ml_rankers_train_predict_and_persist(tmp_path: Path) -> None:
    train_ds = _synthetic_ranking_dataset(n_groups=30)
    val_ds = _synthetic_ranking_dataset(n_groups=10)

    baselines = [
        Phase5FusionRanker().fit(train_ds),
        PopularityBaselineRanker().fit(train_ds),
        WeightedLinearRanker().fit(train_ds),
        LogisticPointwiseRanker(c_reg=1.0, random_state=42).fit(train_ds),
    ]
    for model in baselines:
        preds = model.predict(val_ds.X, groups=val_ds.groups)
        assert preds.shape == (val_ds.n_rows,)
        assert np.all(np.isfinite(preds))

    gbdt = HistGBDTRanker(
        HistGBDTRankerConfig(
            max_iter=30,
            min_samples_leaf=5,
            early_stopping=False,
            random_state=42,
        )
    ).fit(train_ds, val_ds)
    gbdt_preds = gbdt.predict(val_ds.X)
    assert gbdt_preds.shape == (val_ds.n_rows,)
    assert np.all(np.isfinite(gbdt_preds))
    assert gbdt.feature_importances(val_ds) is not None

    for loss_type in ("pairwise_ndcg", "listnet"):
        neural = NeuralLTRRanker(
            NeuralLTRConfig(
                hidden_dims=(16, 8),
                epochs=8,
                batch_groups=8,
                loss_type=loss_type,
                early_stopping_patience=4,
                random_state=42,
            )
        ).fit(train_ds, val_ds)
        p1 = neural.predict(val_ds.X, groups=val_ds.groups)
        assert p1.shape == (val_ds.n_rows,)
        assert np.all(np.isfinite(p1))
        assert neural.feature_importances(val_ds) is not None

        save_dir = tmp_path / f"neural_{loss_type}"
        neural.save(save_dir)
        reloaded = BaseRanker.load(save_dir)
        p2 = reloaded.predict(val_ds.X, groups=val_ds.groups)
        assert np.allclose(p1, p2)


def test_ranker_error_handling_and_empty_inputs(tmp_path: Path) -> None:
    empty_ds = RankingDataset(
        X=np.empty((0, N_FEATURES), dtype=np.float32),
        y=np.empty(0, dtype=np.int32),
        groups=np.empty(0, dtype=np.int32),
        user_ids=np.empty(0, dtype=np.int64),
        item_ids=np.empty(0, dtype=np.int64),
    )
    with pytest.raises(ValueError):
        LogisticPointwiseRanker().fit(empty_ds)
    with pytest.raises(ValueError):
        HistGBDTRanker().fit(empty_ds)
    with pytest.raises(ValueError):
        NeuralLTRRanker().fit(empty_ds)

    with pytest.raises(FileNotFoundError):
        BaseRanker.load(tmp_path / "missing_ranker")
