from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.retrieval import (
    EmbeddingStore,
    ExactVectorIndex,
    FaissANNVectorIndex,
    VectorIndexConfig,
    build_vector_index,
    load_vector_index,
    normalize_vectors,
)


def _sample_store() -> EmbeddingStore:
    rng = np.random.default_rng(7)
    item_ids = np.array([1001, 1002, 1003, 1004, 1005, 1006, 9999, 8888], dtype=np.int64)
    vecs = rng.normal(size=(8, 16)).astype(np.float32)
    # Force deterministic clusters
    vecs[0] = np.array([1.0, 0.1] + [0.0] * 14, dtype=np.float32)
    vecs[1] = np.array([0.95, 0.2] + [0.0] * 14, dtype=np.float32)
    vecs[2] = np.array([0.0, 1.0] + [0.0] * 14, dtype=np.float32)
    # Inject non-finite and zero-norm rows to verify filtering
    vecs[6, 0] = np.nan
    vecs[7, :] = 0.0
    categories = {
        1001: "Skin Care",
        1002: "Skin Care",
        1003: "Hair Care & Styling",
        1004: "Skin Care",
        1005: "Makeup",
        1006: "Skin Care",
    }
    return EmbeddingStore.from_arrays(item_ids, vecs, item_categories=categories)


def test_embedding_store_filters_invalid_and_preserves_ids() -> None:
    store = _sample_store()
    assert store.n_items == 6
    assert store.dropped_invalid_count == 2
    assert not store.has_item(9999)
    assert not store.has_item(8888)
    assert store.row_of(1001) == 0
    norms = np.linalg.norm(store.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_exact_and_ann_retrieval_filtering_and_exclusion() -> None:
    store = _sample_store()
    query = store.get_vector(1001)
    assert query is not None

    for backend in ("exact", "faiss_hnsw", "faiss_ivf"):
        cfg = VectorIndexConfig(
            backend=backend,  # type: ignore[arg-type]
            hnsw_m=8,
            ef_construction=40,
            ef_search=32,
            ivf_nlist=2,
            ivf_nprobe=2,
        )
        index = build_vector_index(store, cfg)
        hits = index.search_vector(query, k=3, exclude_items={1001})
        hit_ids = [iid for iid, _ in hits]
        assert 1001 not in hit_ids
        assert len(hit_ids) == 3
        assert len(set(hit_ids)) == len(hit_ids)
        assert hit_ids[0] == 1002

        cat_hits = index.search_vector(query, k=5, category="Skin Care", exclude_items={1001})
        assert all(store.item_categories[iid] == "Skin Care" for iid, _ in cat_hits)
        assert len(cat_hits) == 3  # Only 4 Skin Care items total, 1 excluded

        unknown_cat = index.search_vector(query, k=5, category="NonExistent")
        assert unknown_cat == []


def test_empty_zero_and_non_finite_queries_handled_safely() -> None:
    store = _sample_store()
    index = ExactVectorIndex(store)
    assert index.search_vector(np.zeros(16, dtype=np.float32), k=5) == []
    assert index.search_vector(np.full(16, np.nan, dtype=np.float32), k=5) == []
    assert index.search_vector(np.array([], dtype=np.float32), k=5) == []
    assert index.similar_items(424242, k=5) == []

    with pytest.raises(ValueError, match="k must be greater than 0"):
        index.search_vector(np.ones(16, dtype=np.float32), k=0)


def test_faiss_persistence_roundtrip(tmp_path: Path) -> None:
    store = _sample_store()
    cfg = VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16)
    index = FaissANNVectorIndex(store, cfg)

    # Even with a subdirectory containing Unicode characters, save/load must work cleanly on Windows
    target_dir = tmp_path / "ann_测试"
    index.save(target_dir)
    loaded = load_vector_index(target_dir)

    assert loaded.n_items == index.n_items
    assert loaded.dim == index.dim
    assert isinstance(loaded, FaissANNVectorIndex)
    assert index.similar_items(1001, k=2) == loaded.similar_items(1001, k=2)


def test_normalize_vectors_edge_cases() -> None:
    arr = np.array([[3.0, 4.0], [0.0, 0.0], [np.inf, 1.0]], dtype=np.float32)
    normed, valid = normalize_vectors(arr)
    assert valid.tolist() == [True, False, False]
    assert np.allclose(normed[0], np.array([0.6, 0.8], dtype=np.float32))
    assert np.all(normed[1] == 0.0)
    assert np.all(normed[2] == 0.0)


def test_content_recommender_from_vector_index_and_als_cache() -> None:
    from datetime import UTC, datetime

    from src.recommenders.content_based import ContentBasedRecommender
    from src.recommenders.implicit_mf import ImplicitMFRecommender

    store = _sample_store()
    index = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16),
    )
    cb = ContentBasedRecommender.from_vector_index(index)
    assert cb.embeddings is store.embeddings
    assert cb.item_ids is store.item_ids

    ts = datetime(2026, 1, 10, tzinfo=UTC)
    scored = cb.recommend_batch_with_scores(
        user_histories={1: [{"item_id": 1001, "rating": 5.0, "event_ts": ts}]},
        k=3,
        exclude_seen=True,
    )
    rec_ids = [iid for iid, _ in scored[1]]
    assert 1001 not in rec_ids
    assert rec_ids[0] == 1002

    als = ImplicitMFRecommender(factors=4, iterations=2, random_state=42).fit(
        [
            {"user_id": 1, "item_id": 10, "rating": 5.0, "event_ts": ts},
            {"user_id": 1, "item_id": 11, "rating": 5.0, "event_ts": ts},
            {"user_id": 2, "item_id": 10, "rating": 5.0, "event_ts": ts},
            {"user_id": 2, "item_id": 12, "rating": 5.0, "event_ts": ts},
        ]
    )
    before = als.recommend_batch_with_scores({1: [{"item_id": 10}], 999: []}, k=2)
    als.validate_and_cache_inference_state()
    assert not als.user_factors.flags.writeable
    assert not als.item_factors.flags.writeable
    after = als.recommend_batch_with_scores({1: [{"item_id": 10}], 999: []}, k=2)
    assert before == after


def test_faiss_dimension_and_count_mismatch_raises(tmp_path: Path) -> None:
    import faiss

    store = _sample_store()
    cfg = VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16)
    index = FaissANNVectorIndex(store, cfg)
    target = tmp_path / "mismatched"
    index.save(target)

    # Replace persisted FAISS index with mismatched dimension (4 instead of 16)
    bad_faiss = faiss.IndexHNSWFlat(4, 8, faiss.METRIC_INNER_PRODUCT)
    bad_faiss.add(np.ones((store.n_items, 4), dtype=np.float32))
    (target / "faiss.index").write_bytes(faiss.serialize_index(bad_faiss).tobytes())

    with pytest.raises(ValueError, match="dimension mismatch"):
        load_vector_index(target)

    # Same dim (16), wrong vector count
    bad_count = faiss.IndexHNSWFlat(store.dim, 8, faiss.METRIC_INNER_PRODUCT)
    bad_count.add(np.ones((2, store.dim), dtype=np.float32))
    (target / "faiss.index").write_bytes(faiss.serialize_index(bad_count).tobytes())

    with pytest.raises(ValueError, match="vector count mismatch"):
        load_vector_index(target)

    # Same dim & count, wrong FAISS index backend type (IndexFlatIP under faiss_hnsw)
    bad_type = faiss.IndexFlatIP(store.dim)
    bad_type.add(np.ones((store.n_items, store.dim), dtype=np.float32))
    (target / "faiss.index").write_bytes(faiss.serialize_index(bad_type).tobytes())

    with pytest.raises(ValueError, match="type mismatch"):
        load_vector_index(target)


def test_constructor_validation_and_injected_index() -> None:
    import faiss

    # Empty store initializes cleanly without building FAISS index
    empty_store = EmbeddingStore(
        item_ids=np.array([], dtype=np.int64),
        embeddings=np.empty((0, 8), dtype=np.float32),
    )
    empty_idx = FaissANNVectorIndex(empty_store, VectorIndexConfig(backend="faiss_hnsw"))
    assert empty_idx._index is None
    assert empty_idx.search_vector(np.ones(8, dtype=np.float32), k=3) == []

    store = _sample_store()
    with pytest.raises(ValueError, match="does not support backend"):
        FaissANNVectorIndex(store, VectorIndexConfig(backend="exact"))

    # Injecting L2 metric instead of inner product fails cleanly
    l2_idx = faiss.IndexHNSWFlat(store.dim, 8, faiss.METRIC_L2)
    l2_idx.add(store.embeddings)
    with pytest.raises(ValueError, match="metric mismatch"):
        FaissANNVectorIndex(store, VectorIndexConfig(backend="faiss_hnsw"), faiss_index=l2_idx)

    # Injecting non-HNSW index under faiss_hnsw fails cleanly
    flat_ip = faiss.IndexFlatIP(store.dim)
    flat_ip.add(store.embeddings)
    with pytest.raises(ValueError, match="type mismatch"):
        FaissANNVectorIndex(store, VectorIndexConfig(backend="faiss_hnsw"), faiss_index=flat_ip)

    # Injecting aligned HNSW index succeeds
    good_hnsw = faiss.IndexHNSWFlat(store.dim, 8, faiss.METRIC_INNER_PRODUCT)
    good_hnsw.add(store.embeddings)
    wrapped = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16),
        faiss_index=good_hnsw,
    )
    assert wrapped._index is good_hnsw
    assert len(wrapped.similar_items(1001, k=2)) == 2


def test_loaded_index_preserves_metadata_metric_and_item_mapping(tmp_path: Path) -> None:
    import json

    import faiss

    store = _sample_store()
    idx = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16),
    )
    target = tmp_path / "verify_meta"
    idx.save(target)
    loaded = load_vector_index(target)
    assert isinstance(loaded, FaissANNVectorIndex)
    assert loaded._index is not None
    assert loaded.dim == store.dim
    assert loaded.n_items == store.n_items
    assert int(loaded._index.d) == store.dim
    assert int(loaded._index.ntotal) == store.n_items
    assert int(loaded._index.metric_type) == int(faiss.METRIC_INNER_PRODUCT)
    for iid in store.item_ids.tolist():
        assert loaded.store.row_of(int(iid)) == store.row_of(int(iid))

    # Corrupt store_meta n_items check
    meta_path = target / "store_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["n_items"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="item count"):
        load_vector_index(target)


def test_search_batch_executes_once_with_and_without_tracing() -> None:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from src.observability import TracingManager

    store = _sample_store()
    index = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=16),
    )
    real_faiss = index._index
    assert real_faiss is not None

    class _SpyFaissIndex:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.search_calls = 0

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def search(
            self,
            x: np.ndarray,
            k: int,
            *,
            params: object = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.search_calls += 1
            return self._inner.search(x, k, params=params)  # type: ignore[attr-defined]

    spy = _SpyFaissIndex(real_faiss)
    index._index = spy  # type: ignore[assignment]
    q = store.embeddings[:2]

    # 1. Without tracing: exactly one search call
    res_no_trace = index.search_batch(q, k=3)
    assert len(res_no_trace) == 2
    assert spy.search_calls == 1

    # 2. With tracing enabled: still exactly one additional search call inside retrieval.ann_search
    exporter = InMemorySpanExporter()
    tm = TracingManager(enabled=True, service_name="spy-test", custom_exporter=exporter)
    with tm.start_span("parent.search"):
        res_traced = index.search_batch(q, k=3)
    tm.shutdown()

    assert spy.search_calls == 2
    assert res_traced == res_no_trace
    span_names = [s.name for s in exporter.get_finished_spans()]
    assert "retrieval.ann_search" in span_names


def test_concurrent_hnsw_searches_do_not_mutate_efsearch() -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = _sample_store()
    index = FaissANNVectorIndex(
        store,
        VectorIndexConfig(backend="faiss_hnsw", hnsw_m=8, ef_construction=40, ef_search=4),
    )
    assert index._index is not None
    q0 = store.get_vector(1001)
    assert q0 is not None
    expected_k1 = index.search_vector(q0, k=1, exclude_items={1001})
    expected_k4 = index.search_vector(q0, k=4, exclude_items={1001})
    assert int(index._index.hnsw.efSearch) == 4

    def _worker(i: int) -> tuple[int, list[tuple[int, float]], int]:
        k_req = 1 if i % 2 == 0 else 4
        res = index.search_vector(q0, k=k_req, exclude_items={1001})
        ef_now = int(index._index.hnsw.efSearch)  # type: ignore[union-attr]
        return k_req, res, ef_now

    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(_worker, range(32)))

    assert int(index._index.hnsw.efSearch) == 4
    for k_req, res, ef_now in outputs:
        assert ef_now == 4
        assert res == (expected_k1 if k_req == 1 else expected_k4)
