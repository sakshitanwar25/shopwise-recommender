from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.features.interaction_matrix import build_interaction_matrix
from src.recommenders.implicit_mf import ImplicitMFRecommender
from src.recommenders.popularity import PopularityRecommender


def _dense_hkv_reference(
    R_dense: np.ndarray,
    alpha: float,
    reg: float,
    factors: int,
    iterations: int,
    seed: int,
    init_std: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Independent dense HKV Implicit ALS reference implementation for tiny test fixtures.
    Builds explicit dense P and C matrices and solves full linear systems directly.
    """
    n_users, n_items = R_dense.shape
    P = (R_dense > 0.0).astype(np.float64)
    C = 1.0 + alpha * R_dense.astype(np.float64)

    active_u = np.sum(R_dense > 0.0, axis=1) > 0
    active_i = np.sum(R_dense > 0.0, axis=0) > 0

    rng = np.random.default_rng(seed)
    X = np.zeros((n_users, factors), dtype=np.float64)
    Y = np.zeros((n_items, factors), dtype=np.float64)
    if np.any(active_u):
        X[active_u] = rng.normal(
            0.0, init_std, size=(int(np.count_nonzero(active_u)), factors)
        ).astype(np.float32).astype(np.float64)
    if np.any(active_i):
        Y[active_i] = rng.normal(
            0.0, init_std, size=(int(np.count_nonzero(active_i)), factors)
        ).astype(np.float32).astype(np.float64)

    objectives: list[float] = []
    eye = reg * np.eye(factors, dtype=np.float64)

    for _ in range(iterations):
        # User updates directly from dense C_u = diag(C[u])
        for u in range(n_users):
            Cu = np.diag(C[u])
            lhs = Y.T @ Cu @ Y + eye
            rhs = Y.T @ (C[u] * P[u])
            X[u] = np.linalg.solve(lhs, rhs)
        X = X.astype(np.float32).astype(np.float64)

        # Item updates directly from dense C_i = diag(C[:, i])
        for i in range(n_items):
            Ci = np.diag(C[:, i])
            lhs = X.T @ Ci @ X + eye
            rhs = X.T @ (C[:, i] * P[:, i])
            Y[i] = np.linalg.solve(lhs, rhs)
        Y = Y.astype(np.float32).astype(np.float64)

        preds = X @ Y.T
        obj = float(
            np.sum(C * np.square(P - preds))
            + reg * (np.sum(X * X) + np.sum(Y * Y))
        )
        objectives.append(obj)

    return X, Y, objectives


def _synthetic_interactions() -> pl.DataFrame:
    # Includes:
    # - User 1: multiple interactions (deg=2, items 101, 102)
    # - User 2: multiple interactions (deg=3, items 101, 102, 103)
    # - User 3: single positive interaction (deg=1, item 101) -> tests Sherman-Morrison
    # - User 4: multiple interactions (deg=2, items 103, 104)
    # - User 5: ONLY negative interaction (rating 1.0 on 105) -> deg=0 active user & deg=0 item 105
    # - User 6: high-degree synthetic user (deg=10 if extended, tested separately too)
    return pl.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 2, 3, 4, 4, 5],
            "item_id": [101, 102, 101, 102, 103, 101, 103, 104, 105],
            "event_type": ["review"] * 9,
            "rating": [5.0, 4.0, 5.0, 3.0, 5.0, 5.0, 4.0, 5.0, 1.0],
        }
    )


def test_preference_and_confidence_construction() -> None:
    df = _synthetic_interactions()
    data = build_interaction_matrix(df, weighting="confidence_weighted")
    R_dense = data.matrix.toarray()

    # Check exact Gate 2 weights -> P and C = 1 + alpha * R
    u1 = data.user_index(1)
    u2 = data.user_index(2)
    u5 = data.user_index(5)
    i101 = data.item_index(101)
    i102 = data.item_index(102)
    i105 = data.item_index(105)

    assert R_dense[u1, i101] == pytest.approx(2.0)  # rating 5.0
    assert R_dense[u2, i102] == pytest.approx(0.5)  # rating 3.0
    assert R_dense[u5, i105] == pytest.approx(0.0)  # rating 1.0 excluded

    alpha = 40.0
    C_dense = 1.0 + alpha * R_dense
    assert C_dense[u1, i101] == pytest.approx(81.0)
    assert C_dense[u2, i102] == pytest.approx(21.0)
    assert C_dense[u5, i105] == pytest.approx(1.0)


def test_als_matches_dense_reference_updates_and_objective() -> None:
    df = _synthetic_interactions()
    data = build_interaction_matrix(df, weighting="confidence_weighted")
    R_dense = data.matrix.toarray()

    alpha = 20.0
    reg = 0.5
    factors = 4
    iterations = 6
    seed = 123

    X_ref, Y_ref, obj_ref = _dense_hkv_reference(
        R_dense=R_dense,
        alpha=alpha,
        reg=reg,
        factors=factors,
        iterations=iterations,
        seed=seed,
    )

    model = ImplicitMFRecommender(
        factors=factors,
        regularization=reg,
        alpha=alpha,
        iterations=iterations,
        random_state=seed,
    ).fit(data)

    # Exact factor shape and zero vectors for deg=0 user (5) and deg=0 item (105)
    assert model.user_factors.shape == (data.n_users, factors)
    assert model.item_factors.shape == (data.n_items, factors)
    assert np.allclose(model.user_factors[data.user_index(5)], 0.0)
    assert np.allclose(model.item_factors[data.item_index(105)], 0.0)

    # Sparse/Sherman-Morrison/batched updates match naive dense reference tightly
    np.testing.assert_allclose(model.user_factors, X_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.item_factors, Y_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.objective_history, obj_ref, rtol=1e-5, atol=1e-5)
    assert model.compute_objective() == pytest.approx(obj_ref[-1], rel=1e-5, abs=1e-5)

    # Objective decreases monotonically across ALS iterations
    for prev, curr in zip(model.objective_history, model.objective_history[1:], strict=False):
        assert curr <= prev + 1e-6


def test_high_degree_solver_branch_matches_dense_reference() -> None:
    # Build user 1 with deg=10 (> batched_max_degree=8) to cover Case 3 high-degree branch
    rows = [
        {"user_id": 1, "item_id": 100 + j, "event_type": "review", "rating": 5.0}
        for j in range(10)
    ] + [
        {"user_id": 2, "item_id": 100 + j, "event_type": "review", "rating": 4.0}
        for j in range(3)
    ]
    data = build_interaction_matrix(rows, weighting="confidence_weighted")

    X_ref, Y_ref, obj_ref = _dense_hkv_reference(
        data.matrix.toarray(), alpha=10.0, reg=0.1, factors=3, iterations=3, seed=7
    )
    model = ImplicitMFRecommender(
        factors=3, regularization=0.1, alpha=10.0, iterations=3, random_state=7
    ).fit(data)

    np.testing.assert_allclose(model.user_factors, X_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.item_factors, Y_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(model.objective_history, obj_ref, rtol=1e-5, atol=1e-5)


def test_recommendations_seen_exclusion_and_fallback() -> None:
    from datetime import UTC, datetime

    ts = datetime(2026, 1, 1, tzinfo=UTC)
    df = _synthetic_interactions().with_columns(pl.lit(ts).alias("event_ts"))

    pop = PopularityRecommender().fit(df.to_dicts())
    model_no_fb = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=10, random_state=42
    ).fit(df)

    # User 1 has seen {101, 102}; ALS recommends unseen active items {103, 104}
    recs_u1 = model_no_fb.recommend(user_id=1, k=5)
    assert 101 not in recs_u1
    assert 102 not in recs_u1
    assert 105 not in recs_u1  # inactive item (deg=0)
    assert len(recs_u1) == len(set(recs_u1))
    assert set(recs_u1).issubset({103, 104})

    # Unknown user and deg-0 negative-only user receive [] without fallback
    assert model_no_fb.recommend(user_id=999, k=5) == []
    assert model_no_fb.recommend(user_id=5, k=5) == []

    # With fallback recommender, unknown and deg-0 users receive valid unseen fallback items
    model_with_fb = ImplicitMFRecommender(
        factors=4,
        regularization=0.1,
        alpha=20.0,
        iterations=10,
        random_state=42,
        fallback_recommender=pop,
    ).fit(df)

    unknown_recs = model_with_fb.recommend(user_id=999, k=3, history=[])
    assert len(unknown_recs) == 3
    assert len(unknown_recs) == len(set(unknown_recs))

    neg_user_recs = model_with_fb.recommend(
        user_id=5, k=3, history=[{"item_id": 105, "rating": 1.0}]
    )
    assert 105 not in neg_user_recs
    assert len(neg_user_recs) == 3


def test_batch_parity_similar_items_and_edge_cases() -> None:
    df = _synthetic_interactions()
    model = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=8, random_state=42
    ).fit(df)

    histories = {
        1: [{"item_id": 101, "rating": 5.0}, {"item_id": 102, "rating": 4.0}],
        3: [{"item_id": 101, "rating": 5.0}],
        5: [{"item_id": 105, "rating": 1.0}],  # deg=0 negative user
        999: [],  # unknown empty user
    }
    batch = model.recommend_batch(histories, k=3)
    assert list(batch.keys()) == [1, 3, 5, 999]
    for uid, hist in histories.items():
        assert model.recommend(user_id=uid, k=3, history=hist) == batch[uid]

    # Similar items
    sim_101 = model.similar_items(101, k=3)
    assert 101 not in sim_101
    assert 105 not in sim_101
    assert len(sim_101) == len(set(sim_101))
    assert model.similar_items(105, k=3) == []  # inactive item
    assert model.similar_items(999999, k=3) == []  # unknown item

    # Invalid k
    with pytest.raises(ValueError, match="k must be greater than 0"):
        model.recommend(1, k=0)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        model.recommend(1, k=-1)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        model.similar_items(101, k=0)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        model.recommend_batch({1: []}, k=0)


def test_non_finite_guard_reproducibility_and_save_load(tmp_path: Path) -> None:
    df = _synthetic_interactions()
    m1 = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=5, random_state=99
    ).fit(df)
    m2 = ImplicitMFRecommender(
        factors=4, regularization=0.1, alpha=20.0, iterations=5, random_state=99
    ).fit(df)

    assert np.array_equal(m1.user_factors, m2.user_factors)
    assert np.array_equal(m1.item_factors, m2.item_factors)
    assert m1.objective_history == m2.objective_history

    save_dir = tmp_path / "implicit_als"
    m1.save(save_dir)
    loaded = ImplicitMFRecommender.load(save_dir)

    assert np.array_equal(loaded.user_factors, m1.user_factors)
    assert np.array_equal(loaded.item_factors, m1.item_factors)
    assert loaded.objective_history == m1.objective_history
    assert loaded.recommend(1, k=3) == m1.recommend(1, k=3)
    assert loaded.similar_items(101, k=3) == m1.similar_items(101, k=3)

    # Non-finite factor guard
    loaded.user_factors[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="Non-finite"):
        loaded.recommend_batch({int(loaded.interaction_data.user_ids[0]): []}, k=3)  # type: ignore[union-attr]

    loaded.user_factors[0, 0] = 0.0
    loaded.item_factors[0, 0] = np.inf
    with pytest.raises(FloatingPointError, match="Non-finite"):
        loaded.similar_items(int(loaded.interaction_data.item_ids[0]), k=3)  # type: ignore[union-attr]
