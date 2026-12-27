from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProductDetailResponse(BaseModel):
    """Catalog metadata returned strictly from enriched_items.parquet."""

    product_id: int = Field(examples=[7346721224331189290])
    source_item_id: str | None = Field(default=None, examples=["0005946468"])
    product_title: str = Field(examples=["Patanjali Moisturizer Cream - Pack of 2"])
    inferred_category: str = Field(examples=["Skin Care"])
    main_category: str | None = Field(default=None, examples=["All Beauty"])
    price: float | None = Field(default=None, examples=[19.99])
    average_rating: float | None = Field(default=None, examples=[4.5])
    rating_number: int | None = Field(default=None, examples=[120])
    image_url: str | None = Field(default=None)
    product_description: str | None = Field(default=None)
    product_features: str | None = Field(default=None)
    product_details: str | None = Field(default=None)


class CatalogProductItem(BaseModel):
    """Lightweight product card representation strictly from enriched_items.parquet."""

    product_id: int = Field(examples=[7346721224331189290])
    source_item_id: str | None = Field(default=None, examples=["0005946468"])
    product_title: str = Field(examples=["Patanjali Moisturizer Cream - Pack of 2"])
    inferred_category: str = Field(examples=["Skin Care"])
    price: float | None = Field(default=None, examples=[19.99])
    average_rating: float | None = Field(default=None, examples=[4.5])
    rating_number: int | None = Field(default=None, examples=[120])
    image_url: str | None = Field(default=None)


class ProductListResponse(BaseModel):
    """Paginated product catalog browse and search response."""

    items: list[CatalogProductItem]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    query: str | None = None
    category: str | None = None
    sort: str


class CategorySummaryItem(BaseModel):
    """Category name and actual product count from the catalog."""

    name: str = Field(examples=["Skin Care"])
    product_count: int = Field(ge=0, examples=[18420])


class CategoriesResponse(BaseModel):
    """List of catalog categories with product counts."""

    categories: list[CategorySummaryItem]
    total_products: int = Field(ge=0)


class TrendingProductItem(CatalogProductItem):
    """Trending product backed by time-decayed PopularityRecommender scores."""

    rank: int = Field(ge=1)
    popularity_score: float = Field(ge=0.0)


class TrendingProductsResponse(BaseModel):
    """Top trending products computed from historical training interactions."""

    items: list[TrendingProductItem]
    category: str | None = None
    count: int = Field(ge=0)


class SimilarProductItem(BaseModel):
    """Single similar product with similarity score and optional metadata."""

    product_id: int = Field(examples=[1731821535466864584])
    rank: int = Field(ge=1, examples=[1])
    score: float | None = Field(default=None, examples=[0.874])
    source: Literal["item_item_cf", "content_based"] = Field(examples=["content_based"])
    inferred_category: str | None = Field(default=None, examples=["Skin Care"])
    product_title: str | None = Field(default=None)
    price: float | None = Field(default=None, examples=[19.99])
    average_rating: float | None = Field(default=None, examples=[4.5])
    rating_number: int | None = Field(default=None, examples=[120])
    image_url: str | None = Field(default=None)


class SimilarProductsResponse(BaseModel):
    """Similar-product retrieval response."""

    product_id: int = Field(examples=[7346721224331189290])
    method_used: str = Field(examples=["content_based", "item_item_cf"])
    similar_products: list[SimilarProductItem]
    count: int = Field(ge=0)
