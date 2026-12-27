import { useQuery } from "@tanstack/react-query";
import { shopwiseApi } from "../api/endpoints";
import type { ProductSortOption, SimilarityMethod } from "../types/api";

export function useReadiness() {
  return useQuery({
    queryKey: ["ready"],
    queryFn: shopwiseApi.getReadiness,
    staleTime: 30_000,
    retry: 1,
  });
}

export function useCategories() {
  return useQuery({
    queryKey: ["categories"],
    queryFn: shopwiseApi.getCategories,
    staleTime: 5 * 60_000,
  });
}

export function useTrendingProducts(k = 12, category: string | null = null) {
  return useQuery({
    queryKey: ["trending", k, category],
    queryFn: () => shopwiseApi.getTrendingProducts({ k, category }),
    staleTime: 2 * 60_000,
  });
}

export function useProducts(params: {
  q?: string;
  category?: string | null;
  sort?: ProductSortOption;
  limit?: number;
  offset?: number;
}) {
  return useQuery({
    queryKey: ["products", params],
    queryFn: () => shopwiseApi.listProducts(params),
    placeholderData: (prev) => prev,
    staleTime: 60_000,
  });
}

export function useProductDetail(productId: number | null) {
  return useQuery({
    queryKey: ["product", productId],
    queryFn: () => shopwiseApi.getProductDetail(productId as number),
    enabled: productId !== null && productId > 0,
    staleTime: 5 * 60_000,
  });
}

export function useSimilarProducts(
  productId: number | null,
  k = 8,
  method: SimilarityMethod = "auto",
) {
  return useQuery({
    queryKey: ["similar", productId, k, method],
    queryFn: () => shopwiseApi.getSimilarProducts({ productId: productId as number, k, method }),
    enabled: productId !== null && productId > 0,
    staleTime: 2 * 60_000,
  });
}

export function useRecommendations(params: {
  userId: number | null;
  k?: number;
  excludeSeen?: boolean;
  category?: string | null;
  includeScores?: boolean;
}) {
  return useQuery({
    queryKey: ["recommendations", params],
    queryFn: () =>
      shopwiseApi.getRecommendations({
        userId: params.userId as number,
        k: params.k ?? 12,
        excludeSeen: params.excludeSeen ?? true,
        category: params.category ?? null,
        includeScores: params.includeScores ?? true,
      }),
    enabled: params.userId !== null && params.userId > 0,
    staleTime: 60_000,
  });
}

export function useSampleUsers(limit = 8) {
  return useQuery({
    queryKey: ["sample-users", limit],
    queryFn: () => shopwiseApi.getSampleUsers(limit),
    staleTime: 10 * 60_000,
  });
}

export function useUserHistory(userId: number | null, limit = 20) {
  return useQuery({
    queryKey: ["user-history", userId, limit],
    queryFn: () => shopwiseApi.getUserHistory(userId as number, limit),
    enabled: userId !== null && userId > 0,
    staleTime: 60_000,
  });
}
