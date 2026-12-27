import { apiRequest } from "./client";
import type {
  CategoriesResponse,
  HealthResponse,
  ProductDetailResponse,
  ProductListResponse,
  ProductSortOption,
  ReadinessResponse,
  RecommendationResponse,
  SampleUsersResponse,
  SimilarProductsResponse,
  SimilarityMethod,
  TrendingProductsResponse,
  UserHistoryResponse,
} from "../types/api";

function buildQuery(params: Record<string, string | number | boolean | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      qs.set(key, String(value));
    }
  }
  const encoded = qs.toString();
  return encoded ? `?${encoded}` : "";
}

export const shopwiseApi = {
  getHealth: () => apiRequest<HealthResponse>("/health"),

  getReadiness: () => apiRequest<ReadinessResponse>("/ready"),

  getCategories: () => apiRequest<CategoriesResponse>("/products/categories"),

  getTrendingProducts: (params: { k?: number; category?: string | null } = {}) =>
    apiRequest<TrendingProductsResponse>(
      `/products/trending${buildQuery({ k: params.k ?? 12, category: params.category })}`,
    ),

  listProducts: (params: {
    q?: string;
    category?: string | null;
    sort?: ProductSortOption;
    limit?: number;
    offset?: number;
  }) =>
    apiRequest<ProductListResponse>(
      `/products${buildQuery({
        q: params.q?.trim(),
        category: params.category,
        sort: params.sort ?? "rating_count",
        limit: params.limit ?? 24,
        offset: params.offset ?? 0,
      })}`,
    ),

  getProductDetail: (productId: string) =>
    apiRequest<ProductDetailResponse>(`/products/${encodeURIComponent(productId)}`),

  getSimilarProducts: (params: {
    productId: string;
    k?: number;
    method?: SimilarityMethod;
  }) =>
    apiRequest<SimilarProductsResponse>(
      `/products/${encodeURIComponent(params.productId)}/similar${buildQuery({
        k: params.k ?? 8,
        method: params.method ?? "auto",
      })}`,
    ),

  getRecommendations: (params: {
    userId: string;
    k?: number;
    excludeSeen?: boolean;
    category?: string | null;
    includeScores?: boolean;
  }) =>
    apiRequest<RecommendationResponse>(
      `/recommendations/${encodeURIComponent(params.userId)}${buildQuery({
        k: params.k ?? 12,
        exclude_seen: params.excludeSeen ?? true,
        category: params.category,
        include_scores: params.includeScores ?? true,
      })}`,
    ),

  getSampleUsers: (limit = 8) =>
    apiRequest<SampleUsersResponse>(`/users/sample${buildQuery({ limit })}`),

  getUserHistory: (userId: string, limit = 20) =>
    apiRequest<UserHistoryResponse>(
      `/users/${encodeURIComponent(userId)}/history${buildQuery({ limit })}`,
    ),
};
