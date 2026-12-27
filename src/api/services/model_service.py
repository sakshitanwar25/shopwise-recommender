from __future__ import annotations

import gzip
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.api.config import ApiSettings
from src.api.exceptions import ModelNotReadyError, ResourceNotFoundError
from src.ranking.feature_schema import CATEGORY_TO_ID

if TYPE_CHECKING:
    import polars as pl

    from src.candidate_generation import CandidateGenerationOrchestrator
    from src.ranking import (
        BaseRanker,
        RankedRecommendationEngine,
        RankingFeatureExtractor,
    )
    from src.ranking.feature_extractor import ItemStaticMeta
    from src.recommenders.content_based import ContentBasedRecommender
    from src.recommenders.implicit_mf import ImplicitMFRecommender
    from src.recommenders.item_item_cf import ItemItemCFRecommender
    from src.recommenders.popularity import PopularityRecommender
    from src.retrieval.base_index import BaseVectorIndex

DEFAULT_DECAY_RATE = 0.001

logger = logging.getLogger(__name__)


class CompactHistoryStore:
    """Memory-efficient sorted NumPy index over training interactions (~14 MB RAM)."""

    def __init__(
        self,
        *,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        ratings: np.ndarray,
        timestamps_us: np.ndarray,
    ) -> None:
        self._user_ids = user_ids
        self._item_ids = item_ids
        self._ratings = ratings
        self._timestamps_us = timestamps_us

    @classmethod
    def from_dataframe(cls, df: pl.DataFrame) -> CompactHistoryStore:
        """Construct sorted contiguous arrays from a train interactions DataFrame."""
        sorted_df = df.sort(["user_id", "event_ts", "item_id"])
        user_ids = sorted_df["user_id"].to_numpy().astype(np.int64, copy=False)
        item_ids = sorted_df["item_id"].to_numpy().astype(np.int64, copy=False)
        ratings = (
            sorted_df["rating"]
            .fill_null(np.nan)
            .to_numpy()
            .astype(np.float32, copy=False)
        )
        timestamps_us = (
            sorted_df["event_ts"]
            .dt.epoch(time_unit="us")
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        return cls(
            user_ids=user_ids,
            item_ids=item_ids,
            ratings=ratings,
            timestamps_us=timestamps_us,
        )

    def get_user_history(self, user_id: int) -> list[dict[str, object]]:
        """Retrieve user's past interactions via O(log N) binary search."""
        if self._user_ids.size == 0:
            return []
        uid = int(user_id)
        left = int(np.searchsorted(self._user_ids, uid, side="left"))
        if left >= self._user_ids.size or int(self._user_ids[left]) != uid:
            return []
        right = int(np.searchsorted(self._user_ids, uid, side="right"))

        rows: list[dict[str, object]] = []
        for idx in range(left, right):
            raw_r = float(self._ratings[idx])
            rows.append(
                {
                    "user_id": uid,
                    "item_id": int(self._item_ids[idx]),
                    "event_type": "review",
                    "rating": raw_r if math.isfinite(raw_r) else None,
                    "event_ts": datetime.fromtimestamp(
                        float(self._timestamps_us[idx]) / 1_000_000.0,
                        tz=UTC,
                    ),
                }
            )
        return rows

    def sample_users(self, limit: int = 8) -> tuple[list[tuple[int, int, str]], int]:
        """Return deterministic anonymous sample user IDs across activity levels."""
        if self._user_ids.size == 0:
            return [], 0
        unique_ids, counts = np.unique(self._user_ids, return_counts=True)
        total_users = int(unique_ids.size)
        order = np.argsort(-counts, kind="mergesort")

        def _segment(count: int) -> str:
            if count >= 10:
                return "power"
            if count >= 4:
                return "active"
            return "light"

        picked: list[tuple[int, int, str]] = []
        seen_idx: set[int] = set()
        # Pick top power users, middle active users, and a light user deterministically
        target_positions = [0, 1, 2, total_users // 4, total_users // 2, (total_users * 3) // 4]
        for raw_pos in range(total_users):
            if len(picked) >= limit:
                break
            pos = target_positions[raw_pos] if raw_pos < len(target_positions) else raw_pos
            if pos >= total_users or pos in seen_idx:
                continue
            seen_idx.add(pos)
            idx = int(order[pos])
            cnt = int(counts[idx])
            picked.append((int(unique_ids[idx]), cnt, _segment(cnt)))

        return picked, total_users


def _pick_best_image_url(images: object) -> str | None:
    """Pick a safe HTTPS product image URL from Amazon metadata image entries."""
    if not isinstance(images, list) or not images:
        return None
    main_candidates = [
        img for img in images if isinstance(img, dict) and img.get("variant") == "MAIN"
    ]
    ordered = main_candidates + [
        img for img in images if isinstance(img, dict) and img.get("variant") != "MAIN"
    ]
    for img in ordered:
        for field in ("large", "hi_res", "thumb"):
            raw = img.get(field)
            if isinstance(raw, str) and raw.startswith("https://"):
                return raw
    return None


def _load_image_urls(
    raw_metadata_path: Path | None,
    valid_source_ids: set[str],
) -> dict[str, str]:
    """Build a lightweight source_item_id -> image_url lookup from raw metadata."""
    if raw_metadata_path is None or not raw_metadata_path.exists() or not valid_source_ids:
        return {}
    image_map: dict[str, str] = {}
    opener = gzip.open if raw_metadata_path.suffix == ".gz" else open
    try:
        with opener(raw_metadata_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                asin = record.get("parent_asin")
                if not isinstance(asin, str) or asin not in valid_source_ids or asin in image_map:
                    continue
                url = _pick_best_image_url(record.get("images"))
                if url is not None:
                    image_map[asin] = url
        logger.info(
            "Loaded %d real product image URLs from %s",
            len(image_map),
            raw_metadata_path,
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Could not load product image URLs from %s: %s", raw_metadata_path, exc)
    return image_map


class ProductCatalog:
    """In-memory catalog lookup loaded once from enriched_items.parquet."""

    def __init__(
        self,
        *,
        item_rows: dict[int, dict[str, Any]],
        categories: dict[int, str],
        titles: dict[int, str],
        category_items: dict[str, set[int]],
        static_meta: dict[int, ItemStaticMeta],
    ) -> None:
        self._items = item_rows
        self.categories = categories
        self.titles = titles
        self.category_items = category_items
        self.static_meta = static_meta

    @classmethod
    def from_parquet(
        cls,
        path: Path,
        *,
        raw_metadata_path: Path | None = None,
    ) -> ProductCatalog:
        import polars as pl

        from src.ranking.feature_extractor import ItemStaticMeta

        df = pl.read_parquet(path).select(
            [
                "item_id",
                "source_item_id",
                "product_title",
                "product_description",
                "product_features",
                "main_category",
                "product_details",
                "price",
                "average_rating",
                "rating_number",
                "inferred_category",
            ]
        )
        raw_rows = df.to_dicts()
        valid_asins = {
            str(r["source_item_id"])
            for r in raw_rows
            if isinstance(r.get("source_item_id"), str) and r.get("source_item_id")
        }
        image_urls = _load_image_urls(raw_metadata_path, valid_asins)

        item_rows: dict[int, dict[str, Any]] = {}
        categories: dict[int, str] = {}
        titles: dict[int, str] = {}
        category_items: dict[str, set[int]] = {}
        static_meta: dict[int, ItemStaticMeta] = {}

        for row in raw_rows:
            iid = int(row["item_id"])
            cat = str(row.get("inferred_category") or "Other").strip() or "Other"
            title = str(row.get("product_title") or "").strip()
            categories[iid] = cat
            titles[iid] = title
            category_items.setdefault(cat, set()).add(iid)

            raw_price = row.get("price")
            if raw_price is not None and math.isfinite(float(raw_price)) and float(raw_price) > 0.0:
                price_val: float | None = float(raw_price)
                price_avail = 1.0
                log_price = float(math.log1p(price_val))
            else:
                price_val = None
                price_avail = 0.0
                log_price = float("nan")

            desc = str(row.get("product_description") or "").strip()
            feats = str(row.get("product_features") or "").strip()
            details = str(row.get("product_details") or "").strip()
            non_empty = sum(1 for v in (title, desc, feats, details) if v)
            static_meta[iid] = ItemStaticMeta(
                category=cat,
                category_id=CATEGORY_TO_ID.get(cat, CATEGORY_TO_ID["Unknown"]),
                price_available=price_avail,
                log_price=log_price,
                metadata_completeness=non_empty / 4.0,
            )

            avg_r = row.get("average_rating")
            rat_num = row.get("rating_number")
            src_id = row.get("source_item_id")
            item_rows[iid] = {
                "product_id": iid,
                "source_item_id": src_id,
                "product_title": title or f"Product {iid}",
                "inferred_category": cat,
                "main_category": row.get("main_category"),
                "price": price_val,
                "average_rating": float(avg_r) if avg_r is not None else None,
                "rating_number": int(rat_num) if rat_num is not None else None,
                "image_url": image_urls.get(str(src_id)) if src_id else None,
                "product_description": desc or None,
                "product_features": feats or None,
                "product_details": details or None,
            }

        return cls(
            item_rows=item_rows,
            categories=categories,
            titles=titles,
            category_items=category_items,
            static_meta=static_meta,
        )

    def get(self, product_id: int) -> dict[str, Any] | None:
        return self._items.get(int(product_id))

    def category_summaries(self) -> list[tuple[str, int]]:
        """Return (category_name, product_count) sorted by count descending."""
        return sorted(
            ((cat, len(ids)) for cat, ids in self.category_items.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )

    def list_products(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        sort: str = "rating_count",
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Search, filter, sort, and paginate in-memory catalog metadata."""
        q_norm = (query or "").strip().lower()
        q_tokens = [tok for tok in q_norm.split() if tok]

        if category is not None:
            candidate_ids = self.category_items.get(category, set())
            rows_iter = (self._items[iid] for iid in candidate_ids if iid in self._items)
        else:
            rows_iter = iter(self._items.values())

        matched: list[dict[str, Any]] = []
        for row in rows_iter:
            if q_tokens:
                haystack = " ".join(
                    str(part or "")
                    for part in (
                        row.get("product_title"),
                        row.get("inferred_category"),
                        row.get("source_item_id"),
                        row.get("product_description"),
                    )
                ).lower()
                if not all(tok in haystack for tok in q_tokens):
                    continue
            matched.append(row)

        if sort == "rating":
            matched.sort(
                key=lambda r: (
                    r["average_rating"] is None,
                    -(r["average_rating"] or 0.0),
                    -(r["rating_number"] or 0),
                    r["product_id"],
                )
            )
        elif sort == "price_asc":
            matched.sort(
                key=lambda r: (
                    r["price"] is None,
                    r["price"] if r["price"] is not None else float("inf"),
                    r["product_id"],
                )
            )
        elif sort == "price_desc":
            matched.sort(
                key=lambda r: (
                    r["price"] is None,
                    -(r["price"] if r["price"] is not None else 0.0),
                    r["product_id"],
                )
            )
        elif sort == "title":
            matched.sort(key=lambda r: (str(r["product_title"]).lower(), r["product_id"]))
        else:  # rating_count (default)
            matched.sort(
                key=lambda r: (
                    -(r["rating_number"] or 0),
                    -(r["average_rating"] or 0.0),
                    r["product_id"],
                )
            )

        total = len(matched)
        return matched[offset : offset + limit], total

    def __len__(self) -> int:
        return len(self._items)


class ModelService:
    """Manages lifecycle, loading, readiness, and safe inference access for ML components."""

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.catalog: ProductCatalog | None = None
        self.history_store: CompactHistoryStore | None = None
        self.vector_index: BaseVectorIndex | None = None
        self.content_recommender: ContentBasedRecommender | None = None
        self.item_item_cf_recommender: ItemItemCFRecommender | None = None
        self.implicit_als_recommender: ImplicitMFRecommender | None = None
        self.popularity_recommender: PopularityRecommender | None = None
        self.orchestrator: CandidateGenerationOrchestrator | None = None
        self.feature_extractor: RankingFeatureExtractor | None = None
        self.ranker: BaseRanker | None = None
        self.engine: RankedRecommendationEngine | None = None

        self.candidate_generator_ready: bool = False
        self.ranking_model_ready: bool = False
        self.feature_extractor_ready: bool = False
        self.product_catalog_ready: bool = False
        self.ann_index_ready: bool = False
        self.model_generation: int = 0
        self.missing_artifacts: list[str] = []
        self.initialization_error: str | None = None
        self.load_duration_seconds: float = 0.0

    @property
    def is_ready(self) -> bool:
        return (
            self.candidate_generator_ready
            and self.ranking_model_ready
            and self.feature_extractor_ready
            and self.product_catalog_ready
            and self.engine is not None
        )

    def _reset_state(self) -> None:
        self.catalog = None
        self.history_store = None
        self.vector_index = None
        self.content_recommender = None
        self.item_item_cf_recommender = None
        self.implicit_als_recommender = None
        self.popularity_recommender = None
        self.orchestrator = None
        self.feature_extractor = None
        self.ranker = None
        self.engine = None
        self.candidate_generator_ready = False
        self.ranking_model_ready = False
        self.feature_extractor_ready = False
        self.product_catalog_ready = False
        self.ann_index_ready = False
        self.model_generation += 1
        self.missing_artifacts = []
        self.initialization_error = None

    def _validate_required_paths(self) -> list[str]:
        missing: list[str] = []
        ann_ready_on_disk = (
            self.settings.use_ann_index
            and (self.settings.ann_index_dir / "index_config.json").exists()
            and (self.settings.ann_index_dir / "faiss.index").exists()
            and (self.settings.ann_index_dir / "store_meta.json").exists()
        )
        checks: list[tuple[str, Path]] = [
            ("train_interactions", self.settings.train_path),
            ("product_catalog", self.settings.items_path),
            ("item_item_cf", self.settings.item_item_cf_dir / "config.json"),
            ("item_item_cf", self.settings.item_item_cf_dir / "similarity_matrix.npz"),
            ("implicit_als", self.settings.implicit_als_dir / "config.json"),
            ("implicit_als", self.settings.implicit_als_dir / "user_factors.npy"),
            ("implicit_als", self.settings.implicit_als_dir / "item_factors.npy"),
        ]
        if not ann_ready_on_disk:
            checks.append(("item_embeddings", self.settings.embeddings_path))
        if not self.settings.use_weighted_linear_ranker:
            checks.append(("ranking_model", self.settings.ranker_dir / "model.pkl"))
        for logical_name, path in checks:
            if not path.exists() and logical_name not in missing:
                missing.append(logical_name)
        return missing

    def load_models(self) -> None:
        """Load Phase 5-6 models, metadata, and history store cleanly once."""
        self._reset_state()
        t0 = time.perf_counter()

        missing = self._validate_required_paths()
        if missing:
            self.missing_artifacts = missing
            self.initialization_error = (
                f"Required model or data artifacts unavailable: {', '.join(missing)}"
            )
            logger.error("Model initialization skipped; missing=%s", missing)
            self.load_duration_seconds = time.perf_counter() - t0
            return

        try:
            import polars as pl

            from src.candidate_generation import (
                CandidateGenerationOrchestrator,
                CandidatePoolConfig,
                ContentBasedCandidateGenerator,
                ImplicitALSCandidateGenerator,
                ItemItemCFCandidateGenerator,
                PopularityCandidateGenerator,
                SourceConfig,
            )
            from src.ranking import (
                BaseRanker,
                HistoricalStatisticsStore,
                RankedRecommendationEngine,
                RankingFeatureExtractor,
                WeightedLinearRanker,
            )
            from src.recommenders.content_based import ContentBasedRecommender
            from src.recommenders.implicit_mf import ImplicitMFRecommender
            from src.recommenders.item_item_cf import ItemItemCFRecommender
            from src.recommenders.popularity import PopularityRecommender
            from src.retrieval import load_vector_index

            logger.info("Loading product catalog metadata...")
            self.catalog = ProductCatalog.from_parquet(
                self.settings.items_path,
                raw_metadata_path=self.settings.raw_metadata_path,
            )
            self.product_catalog_ready = True

            logger.info("Loading training interactions for popularity, stats, and history lookup...")
            train_df = pl.read_parquet(
                self.settings.train_path,
                columns=["user_id", "item_id", "event_type", "rating", "event_ts"],
            )
            self.history_store = CompactHistoryStore.from_dataframe(train_df)
            train_rows = train_df.to_dicts()
            del train_df

            pop_rec = PopularityRecommender(decay_rate=DEFAULT_DECAY_RATE).fit(
                train_rows,
                item_categories=self.catalog.categories,
            )
            self.popularity_recommender = pop_rec
            stats_store = HistoricalStatisticsStore.from_interactions(
                train_rows,
                item_categories=self.catalog.categories,
                decay_rate=DEFAULT_DECAY_RATE,
                track_user_ids=set(),  # Runtime histories served from CompactHistoryStore
            )
            del train_rows

            ann_cfg_path = self.settings.ann_index_dir / "index_config.json"
            cb_rec: ContentBasedRecommender | None = None
            if self.settings.use_ann_index and ann_cfg_path.exists():
                logger.info("Loading persisted ANN vector index from %s...", self.settings.ann_index_dir)
                try:
                    loaded_index = load_vector_index(self.settings.ann_index_dir)
                    if loaded_index.dim <= 0 or loaded_index.n_items <= 0:
                        raise ValueError("Loaded ANN vector index is empty or has invalid dimensions")
                    if self.settings.embeddings_path.exists():
                        emb_schema = pl.read_parquet_schema(self.settings.embeddings_path)
                        emb_cols = [c for c in emb_schema if c.startswith("embedding_")]
                        if emb_cols and loaded_index.dim != len(emb_cols):
                            raise ValueError(
                                f"ANN index dim={loaded_index.dim} mismatches embeddings dim={len(emb_cols)}"
                            )
                    self.vector_index = loaded_index
                    self.ann_index_ready = True
                    cb_rec = ContentBasedRecommender.from_vector_index(
                        self.vector_index,
                        embeddings_path=self.settings.embeddings_path,
                    )
                except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
                    if not self.settings.embeddings_path.exists():
                        raise
                    logger.warning(
                        "ANN index incompatible or invalid (%s); falling back to exact embeddings",
                        exc,
                    )
                    self.vector_index = None
                    self.ann_index_ready = False

            if cb_rec is None:
                logger.info("Loading exact ContentBased embeddings (ANN index disabled or absent)...")
                cb_rec = ContentBasedRecommender(
                    embeddings_path=self.settings.embeddings_path
                ).fit()
            self.content_recommender = cb_rec

            logger.info("Loading ItemItemCF and ImplicitALS artifacts...")
            iicf_rec = ItemItemCFRecommender.load(self.settings.item_item_cf_dir)
            self.item_item_cf_recommender = iicf_rec
            als_rec = ImplicitMFRecommender.load(
                self.settings.implicit_als_dir,
                fallback_recommender=None,
            ).validate_and_cache_inference_state()
            self.implicit_als_recommender = als_rec

            pop_gen = PopularityCandidateGenerator(
                pop_rec,
                item_categories=self.catalog.categories,
                infer_category_from_history=True,
            )
            cb_gen = ContentBasedCandidateGenerator(cb_rec, batch_size=64)
            iicf_gen = ItemItemCFCandidateGenerator(iicf_rec)
            als_gen = ImplicitALSCandidateGenerator(als_rec)

            pool_k = self.settings.default_pool_size
            pool_cfg = CandidatePoolConfig(
                sources={
                    "popularity": SourceConfig(enabled=True, top_n=pool_k, weight=1.2),
                    "content_based": SourceConfig(enabled=True, top_n=pool_k, weight=1.5),
                    "item_item_cf": SourceConfig(enabled=True, top_n=pool_k, weight=0.7),
                    "implicit_als": SourceConfig(enabled=True, top_n=pool_k, weight=0.8),
                },
                max_candidates=pool_k,
                fusion_strategy="rrf",
                rrf_k=60,
                failure_policy="isolate",
                enable_fallback=True,
                fallback_source="popularity",
                min_candidates_before_fallback=1,
            )
            self.orchestrator = CandidateGenerationOrchestrator(
                generators={
                    "popularity": pop_gen,
                    "content_based": cb_gen,
                    "item_item_cf": iicf_gen,
                    "implicit_als": als_gen,
                },
                config=pool_cfg,
                fallback_generator=pop_gen,
            )
            self.candidate_generator_ready = True

            self.feature_extractor = RankingFeatureExtractor(
                stats_store=stats_store,
                item_metadata=self.catalog.static_meta,
                content_recommender=cb_rec,
                als_recommender=als_rec,
            )
            self.feature_extractor_ready = True

            if self.settings.use_weighted_linear_ranker:
                self.ranker = WeightedLinearRanker()
            else:
                self.ranker = BaseRanker.load(self.settings.ranker_dir)
            self.ranking_model_ready = True

            self.engine = RankedRecommendationEngine(
                orchestrator=self.orchestrator,
                feature_extractor=self.feature_extractor,
                ranker=self.ranker,
                cold_start_policy=self.settings.cold_start_policy,
            )
            self.load_duration_seconds = time.perf_counter() - t0
            logger.info(
                "ModelService initialized cleanly in %.2fs (catalog=%d, ranker=%s)",
                self.load_duration_seconds,
                len(self.catalog),
                self.ranker.name,
            )
        except Exception as exc:
            self.initialization_error = f"Model initialization failed: {type(exc).__name__}"
            logger.exception("Failed during ModelService initialization")
            self.load_duration_seconds = time.perf_counter() - t0

    def shutdown(self) -> None:
        """Release references cleanly on shutdown."""
        self._reset_state()

    def get_similar_products(
        self,
        *,
        product_id: int,
        k: int = 10,
        method: str = "auto",
    ) -> tuple[str, list[tuple[int, float]]]:
        """Retrieve similar products and raw similarity scores from CF or Content models."""
        if not self.product_catalog_ready or self.catalog is None:
            raise ModelNotReadyError("Product catalog is unavailable.")
        if self.content_recommender is None and self.item_item_cf_recommender is None:
            raise ModelNotReadyError("Similarity models are unavailable.")

        pid = int(product_id)
        if self.catalog.get(pid) is None and (
            self.content_recommender is None or pid not in self.content_recommender._item_index
        ):
            raise ResourceNotFoundError(f"Product {pid} was not found in the catalog.")

        if method in {"collaborative", "auto"} and self.item_item_cf_recommender is not None:
            cf_neighbors = self._cf_similar_with_scores(pid, k)
            if cf_neighbors or method == "collaborative":
                return "item_item_cf", cf_neighbors

        if self.content_recommender is None:
            raise ModelNotReadyError("Content similarity model is unavailable.")
        content_neighbors = self._content_similar_with_scores(pid, k)
        return "content_based", content_neighbors

    def _cf_similar_with_scores(self, product_id: int, k: int) -> list[tuple[int, float]]:
        cf = self.item_item_cf_recommender
        if cf is None or cf.interaction_data is None or cf.similarity_matrix is None:
            return []
        data = cf.interaction_data
        idx = data.item_index(product_id)
        if idx is None:
            return []
        sim = cf.similarity_matrix
        start = int(sim.indptr[idx])
        end = int(sim.indptr[idx + 1])
        if start == end:
            return []
        cols = sim.indices[start:end]
        scores = sim.data[start:end]
        valid = np.isfinite(scores) & (scores > 0.0)
        if not np.any(valid):
            return []
        valid_ids = data.item_ids[cols[valid]]
        valid_scores = scores[valid]
        order = np.lexsort((valid_ids, -valid_scores))
        return [
            (int(valid_ids[pos]), float(valid_scores[pos]))
            for pos in order[:k]
            if int(valid_ids[pos]) != product_id
        ][:k]

    def _content_similar_with_scores(self, product_id: int, k: int) -> list[tuple[int, float]]:
        if self.vector_index is not None:
            return self.vector_index.similar_items(product_id, k=k)
        cb = self.content_recommender
        if cb is None or cb.embeddings.shape[0] == 0:
            return []
        idx = cb._item_index.get(product_id)
        if idx is None:
            return []
        query_vec = cb.embeddings[idx]
        scores = (cb.embeddings @ query_vec).copy()
        scores[idx] = -np.inf
        finite_mask = np.isfinite(scores)
        n_avail = int(np.count_nonzero(finite_mask))
        if n_avail == 0:
            return []
        take = min(k, n_avail)
        top_pos = (
            np.argpartition(-scores, take - 1)[:take]
            if take < len(scores)
            else np.flatnonzero(finite_mask)
        )
        top_ids = cb.item_ids[top_pos]
        top_scores = scores[top_pos]
        order = np.lexsort((top_ids, -top_scores))
        return [
            (int(top_ids[pos]), float(top_scores[pos]))
            for pos in order[:k]
        ]
