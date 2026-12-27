export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export interface ReadinessResponse {
  status: string;
  candidate_generator: string;
  ranking_model: string;
  feature_extractor: string;
  product_catalog: string;
  ann_index: string;
  missing_artifacts: string[];
  detail: string | null;
}

export interface ErrorResponseBody {
  error: string;
  message: string;
  request_id?: string | null;
}

export interface CatalogProductItem {
  product_id: number;
  source_item_id: string | null;
  product_title: string;
  inferred_category: string;
  price: number | null;
  average_rating: number | null;
  rating_number: number | null;
}

export interface ProductListResponse {
  items: CatalogProductItem[];
  total: number;
  offset: number;
  limit: number;
  query: string | null;
  category: string | null;
  sort: ProductSortOption;
}

export type ProductSortOption =
  | "rating_count"
  | "rating"
  | "price_asc"
  | "price_desc"
  | "title";

export interface CategorySummaryItem {
  name: string;
  product_count: number;
}

export interface CategoriesResponse {
  categories: CategorySummaryItem[];
  total_products: number;
}

export interface TrendingProductItem extends CatalogProductItem {
  rank: number;
  popularity_score: number;
}

export interface TrendingProductsResponse {
  items: TrendingProductItem[];
  category: string | null;
  count: number;
}

export interface ProductDetailResponse extends CatalogProductItem {
  main_category: string | null;
  product_description: string | null;
  product_features: string | null;
  product_details: string | null;
}

export interface SimilarProductItem {
  product_id: number;
  rank: number;
  score: number | null;
  source: "item_item_cf" | "content_based";
  inferred_category: string | null;
  product_title: string | null;
  price: number | null;
  average_rating: number | null;
  rating_number: number | null;
}

export interface SimilarProductsResponse {
  product_id: number;
  method_used: string;
  similar_products: SimilarProductItem[];
  count: number;
}

export type SimilarityMethod = "auto" | "content" | "collaborative";

export interface RecommendedProduct {
  product_id: number;
  rank: number;
  score: number | null;
  sources: string[];
  inferred_category: string | null;
  product_title: string | null;
  price: number | null;
  average_rating: number | null;
  rating_number: number | null;
}

export interface RecommendationResponse {
  user_id: number;
  recommendations: RecommendedProduct[];
  count: number;
  used_fallback: boolean;
  fallback_reason: string | null;
  latency_ms: number;
}

export interface SampleUserItem {
  user_id: number;
  interaction_count: number;
  segment: "power" | "active" | "light" | "cold_start" | string;
}

export interface SampleUsersResponse {
  users: SampleUserItem[];
  total_training_users: number;
  cold_start_example_user_id: number;
}

export interface UserHistoryItem {
  product_id: number;
  product_title: string | null;
  inferred_category: string | null;
  price: number | null;
  rating: number | null;
  average_rating: number | null;
  rating_number: number | null;
  event_ts: string;
}

export interface UserHistoryResponse {
  user_id: number;
  items: UserHistoryItem[];
  total_interactions: number;
}
