import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ChevronLeft, ChevronRight, Search, SlidersHorizontal } from "lucide-react";
import { useCategories, useProducts } from "../hooks/useShopwiseQueries";
import type { ProductSortOption } from "../types/api";
import { ProductCard } from "../components/products/ProductCard";
import { EmptyState, ErrorState, ProductGridSkeleton } from "../components/common/States";
import { formatCount } from "../utils/format";

const PAGE_SIZE = 24;

const SORT_OPTIONS: { value: ProductSortOption; label: string }[] = [
  { value: "rating_count", label: "Most Reviewed" },
  { value: "rating", label: "Highest Rated" },
  { value: "price_asc", label: "Price: Low to High" },
  { value: "price_desc", label: "Price: High to Low" },
  { value: "title", label: "Title: A to Z" },
];

export function DiscoverPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialQuery = searchParams.get("q") ?? "";
  const selectedCategory = searchParams.get("category") ?? "";
  const selectedSort = (searchParams.get("sort") as ProductSortOption) || "rating_count";
  const page = Math.max(1, Number(searchParams.get("page") ?? "1") || 1);
  const offset = (page - 1) * PAGE_SIZE;

  const [queryInput, setQueryInput] = useState(initialQuery);
  useEffect(() => {
    setQueryInput(initialQuery);
  }, [initialQuery]);

  const categoriesQuery = useCategories();
  const productsQuery = useProducts({
    q: initialQuery,
    category: selectedCategory || null,
    sort: selectedSort,
    limit: PAGE_SIZE,
    offset,
  });

  const updateParams = (updates: Record<string, string | null>) => {
    const next = new URLSearchParams(searchParams);
    for (const [k, v] of Object.entries(updates)) {
      if (!v) {
        next.delete(k);
      } else {
        next.set(k, v);
      }
    }
    setSearchParams(next);
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    updateParams({ q: queryInput.trim() || null, page: null });
  };

  const total = productsQuery.data?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 border-b border-stone-200 pb-6 md:flex-row md:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-stone-900">
            Product Discovery
          </h1>
          <p className="mt-1 text-sm text-stone-600">
            {productsQuery.data
              ? `Showing ${formatCount(total)} matching products from enriched_items.parquet.`
              : "Search and filter the live ShopWise catalog."}
          </p>
        </div>

        <form onSubmit={handleSearchSubmit} className="flex w-full gap-2 md:w-auto">
          <div className="relative flex-1 md:w-72">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400" />
            <input
              type="search"
              value={queryInput}
              onChange={(e) => setQueryInput(e.target.value)}
              placeholder="Search titles or descriptions..."
              aria-label="Search products"
              className="w-full rounded-lg border border-stone-300 bg-white py-2 pl-9 pr-3 text-sm focus:border-teal-600 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            className="rounded-lg bg-stone-900 px-4 py-2 text-sm font-medium text-white hover:bg-stone-800"
          >
            Search
          </button>
        </form>
      </div>

      {/* Filters & Sort */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => updateParams({ category: null, page: null })}
            className={`rounded-full border px-3 py-1.5 text-xs font-medium transition ${
              !selectedCategory
                ? "border-teal-700 bg-teal-700 text-white"
                : "border-stone-200 bg-white text-stone-700 hover:border-stone-300"
            }`}
          >
            All Categories
          </button>
          {(categoriesQuery.data?.categories ?? []).map((cat) => (
            <button
              key={cat.name}
              type="button"
              onClick={() => updateParams({ category: cat.name, page: null })}
              className={`rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                selectedCategory === cat.name
                  ? "border-teal-700 bg-teal-700 text-white"
                  : "border-stone-200 bg-white text-stone-700 hover:border-stone-300"
              }`}
            >
              {cat.name}
            </button>
          ))}
        </div>

        <label className="flex shrink-0 items-center gap-2 text-xs font-medium text-stone-600">
          <SlidersHorizontal className="h-3.5 w-3.5" />
          Sort
          <select
            value={selectedSort}
            onChange={(e) => updateParams({ sort: e.target.value, page: null })}
            className="rounded-lg border border-stone-300 bg-white px-2.5 py-1.5 text-xs font-medium text-stone-800 focus:border-teal-600 focus:outline-none"
          >
            {SORT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Results */}
      {productsQuery.isLoading ? (
        <ProductGridSkeleton count={12} />
      ) : productsQuery.isError ? (
        <ErrorState
          title="Could not load catalog results"
          error={productsQuery.error}
          onRetry={() => productsQuery.refetch()}
        />
      ) : (productsQuery.data?.items.length ?? 0) === 0 ? (
        <EmptyState
          title="No matching products found"
          description="Try broadening your search keywords or clearing the active category filter."
          action={
            <button
              type="button"
              onClick={() => setSearchParams({})}
              className="rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white hover:bg-teal-800"
            >
              Reset Filters
            </button>
          }
        />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {productsQuery.data?.items.map((item) => (
              <ProductCard
                key={item.product_id}
                productId={item.product_id}
                title={item.product_title}
                category={item.inferred_category}
                imageUrl={item.image_url}
                price={item.price}
                averageRating={item.average_rating}
                ratingNumber={item.rating_number}
              />
            ))}
          </div>

          {totalPages > 1 && (
            <div className="flex items-center justify-between border-t border-stone-200 pt-6 text-sm">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => updateParams({ page: page - 1 > 1 ? String(page - 1) : null })}
                className="inline-flex items-center gap-1 rounded-lg border border-stone-300 bg-white px-3.5 py-2 text-xs font-medium text-stone-700 disabled:cursor-not-allowed disabled:opacity-40 hover:bg-stone-50"
              >
                <ChevronLeft className="h-4 w-4" />
                Previous
              </button>

              <span className="text-xs text-stone-600">
                Page <strong className="text-stone-900">{page}</strong> of{" "}
                <strong className="text-stone-900">{formatCount(totalPages)}</strong>
              </span>

              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => updateParams({ page: String(page + 1) })}
                className="inline-flex items-center gap-1 rounded-lg border border-stone-300 bg-white px-3.5 py-2 text-xs font-medium text-stone-700 disabled:cursor-not-allowed disabled:opacity-40 hover:bg-stone-50"
              >
                Next
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
