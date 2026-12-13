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
    product_description: str | None = Field(default=None)
    product_features: str | None = Field(default=None)
    product_details: str | None = Field(default=None)


class SimilarProductItem(BaseModel):
    """Single similar product with similarity score and optional metadata."""

    product_id: int = Field(examples=[1731821535466864584])
    rank: int = Field(ge=1, examples=[1])
    score: float | None = Field(default=None, examples=[0.874])
    source: Literal["item_item_cf", "content_based"] = Field(examples=["content_based"])
    inferred_category: str | None = Field(default=None, examples=["Skin Care"])
    product_title: str | None = Field(default=None)


class SimilarProductsResponse(BaseModel):
    """Similar-product retrieval response."""

    product_id: int = Field(examples=[7346721224331189290])
    method_used: str = Field(examples=["content_based", "item_item_cf"])
    similar_products: list[SimilarProductItem]
    count: int = Field(ge=0)
