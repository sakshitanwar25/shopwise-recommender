from __future__ import annotations

from fastapi.testclient import TestClient


def test_list_products_search_filter_sort_pagination(api_client: TestClient) -> None:
    resp = api_client.get("/products?limit=2&offset=0&sort=rating_count")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 4
    assert len(body["items"]) == 2
    assert body["items"][0]["product_id"] == 2001

    # Search query
    search_resp = api_client.get("/products?q=hydrating")
    assert search_resp.status_code == 200
    assert search_resp.json()["total"] == 1
    assert search_resp.json()["items"][0]["product_title"] == "Hydrating Serum"

    # Category filter
    cat_resp = api_client.get("/products?category=Skin%20Care")
    assert cat_resp.status_code == 200
    assert cat_resp.json()["total"] == 2

    # Price sort puts missing price last
    price_resp = api_client.get("/products?sort=price_asc")
    assert price_resp.status_code == 200
    prices = [item["price"] for item in price_resp.json()["items"]]
    assert prices == [19.99, 24.5, 32.0, None]

    # Invalid category returns 400
    bad_cat = api_client.get("/products?category=InvalidCategory")
    assert bad_cat.status_code == 400

    # Invalid sort returns 422
    bad_sort = api_client.get("/products?sort=nonexistent")
    assert bad_sort.status_code == 422


def test_categories_and_trending_products(api_client: TestClient) -> None:
    cat_resp = api_client.get("/products/categories")
    assert cat_resp.status_code == 200
    cat_body = cat_resp.json()
    assert cat_body["total_products"] == 4
    assert cat_body["categories"][0]["name"] == "Skin Care"
    assert cat_body["categories"][0]["product_count"] == 2

    trend_resp = api_client.get("/products/trending?k=3")
    assert trend_resp.status_code == 200
    trend_body = trend_resp.json()
    assert trend_body["count"] == 3
    assert trend_body["items"][0]["rank"] == 1
    assert trend_body["items"][0]["popularity_score"] > 0

    trend_cat = api_client.get("/products/trending?k=5&category=Skin%20Care")
    assert trend_cat.status_code == 200
    assert all(i["inferred_category"] == "Skin Care" for i in trend_cat.json()["items"])


def test_sample_users_and_user_history(api_client: TestClient) -> None:
    sample_resp = api_client.get("/users/sample?limit=4")
    assert sample_resp.status_code == 200
    sample_body = sample_resp.json()
    assert sample_body["total_training_users"] == 4
    assert len(sample_body["users"]) >= 1
    assert all(u["user_id"] > 0 and u["interaction_count"] >= 1 for u in sample_body["users"])

    hist_resp = api_client.get("/users/1002/history?limit=10")
    assert hist_resp.status_code == 200
    hist_body = hist_resp.json()
    assert hist_body["user_id"] == 1002
    assert hist_body["total_interactions"] == 2
    assert len(hist_body["items"]) == 2
    assert hist_body["items"][0]["product_title"] is not None

    cold_hist = api_client.get("/users/999999999/history")
    assert cold_hist.status_code == 200
    assert cold_hist.json()["total_interactions"] == 0
    assert cold_hist.json()["items"] == []


def test_recommendations_and_similar_include_optional_catalog_metadata(
    api_client: TestClient,
) -> None:
    rec_resp = api_client.get("/recommendations/1001?k=2")
    assert rec_resp.status_code == 200
    rec_item = rec_resp.json()["recommendations"][0]
    assert "price" in rec_item
    assert "average_rating" in rec_item
    assert "rating_number" in rec_item

    sim_resp = api_client.get("/products/2001/similar?k=2&method=content")
    assert sim_resp.status_code == 200
    sim_item = sim_resp.json()["similar_products"][0]
    assert "price" in sim_item
    assert "average_rating" in sim_item
    assert "rating_number" in sim_item
