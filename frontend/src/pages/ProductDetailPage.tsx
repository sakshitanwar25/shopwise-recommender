import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Star } from "lucide-react";
import { useProductDetail, useSimilarProducts } from "../hooks/useShopwiseQueries";
import { useUserProfile } from "../hooks/useUserProfile";
import type { SimilarityMethod } from "../types/api";
import { ProductImage } from "../components/common/ProductImage";
import { Badge, SourceBadge } from "../components/common/Badge";
import { ProductCard } from "../components/products/ProductCard";
import { EmptyState, ErrorState, ProductGridSkeleton } from "../components/common/States";
import {
  formatCount,
  formatPrice,
  formatRating,
  parsePositiveUserId,
} from "../utils/format";

const SIM_METHODS: { value: SimilarityMethod; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: "content", label: "Content (FAISS)" },
  { value: "collaborative", label: "Item-Item CF" },
];

export function ProductDetailPage() {
  const { productId: rawId = "" } = useParams();
  const productId = parsePositiveUserId(rawId);
  const [method, setMethod] = useState<SimilarityMethod>("auto");
  const { recordViewedProduct } = useUserProfile();

  const detailQuery = useProductDetail(productId);
  const similarQuery = useSimilarProducts(productId, 8, method);

  useEffect(() => {
    if (productId !== null && detailQuery.data) {
      recordViewedProduct(productId);
    }
  }, [productId, detailQuery.data, recordViewedProduct]);

  if (productId === null) {
    return (
      <EmptyState
        title="Invalid product ID"
        description="Product identifiers must be positive numeric IDs."
        action={
          <Link
            to="/discover"
            className="rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white hover:bg-teal-800"
          >
            Back to Discover
          </Link>
        }
      />
    );
  }

  return (
    <div className="space-y-12">
      <Link
        to="/discover"
        className="inline-flex items-center gap-1.5 text-sm font-medium text-stone-600 hover:text-teal-700"
      >
        <ArrowLeft className="h-4 w-4" />
        Back to Discovery
      </Link>

      {detailQuery.isLoading ? (
        <div className="h-72 animate-pulse rounded-3xl border border-stone-200 bg-white" />
      ) : detailQuery.isError ? (
        <ErrorState
          title="Product not found"
          error={detailQuery.error}
          onRetry={() => detailQuery.refetch()}
        />
      ) : (
        detailQuery.data && (
          <section className="grid grid-cols-1 gap-8 rounded-3xl border border-stone-200 bg-white p-6 sm:p-10 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <ProductImage
                imageUrl={detailQuery.data.image_url}
                alt={detailQuery.data.product_title}
                category={detailQuery.data.inferred_category}
                size="lg"
              />
              {!detailQuery.data.image_url && (
                <p className="mt-3 text-center text-[11px] text-stone-400">
                  No product image available in Amazon metadata; displaying category
                  placeholder.
                </p>
              )}
            </div>

            <div className="flex flex-col lg:col-span-7">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone="brand">{detailQuery.data.inferred_category}</Badge>
                {detailQuery.data.main_category && (
                  <Badge>{detailQuery.data.main_category}</Badge>
                )}
              </div>

              <h1 className="mt-4 text-2xl font-bold tracking-tight text-stone-900 sm:text-3xl">
                {detailQuery.data.product_title}
              </h1>

              <div className="mt-4 flex flex-wrap items-center gap-5 border-b border-stone-100 pb-5">
                <span className="text-2xl font-bold text-stone-900">
                  {formatPrice(detailQuery.data.price)}
                </span>
                {detailQuery.data.average_rating !== null && (
                  <span className="inline-flex items-center gap-1.5 text-sm text-stone-700">
                    <Star className="h-4 w-4 fill-amber-400 text-amber-400" />
                    <strong className="text-stone-900">
                      {formatRating(detailQuery.data.average_rating)}
                    </strong>
                    <span className="text-stone-400">
                      ({formatCount(detailQuery.data.rating_number)} reviews)
                    </span>
                  </span>
                )}
              </div>

              <div className="mt-5 space-y-4 text-sm leading-relaxed text-stone-700">
                {detailQuery.data.product_description && (
                  <div>
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                      Description
                    </h2>
                    <p className="mt-1">{detailQuery.data.product_description}</p>
                  </div>
                )}

                {detailQuery.data.product_features && (
                  <div>
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                      Features
                    </h2>
                    <p className="mt-1">{detailQuery.data.product_features}</p>
                  </div>
                )}

                {detailQuery.data.product_details && (
                  <div>
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                      Details
                    </h2>
                    <p className="mt-1 text-xs text-stone-600">
                      {detailQuery.data.product_details}
                    </p>
                  </div>
                )}
              </div>

              <div className="mt-auto flex flex-wrap gap-x-6 gap-y-1 border-t border-stone-100 pt-5 font-mono text-xs text-stone-400">
                <span>product_id: {detailQuery.data.product_id}</span>
                {detailQuery.data.source_item_id && (
                  <span>ASIN: {detailQuery.data.source_item_id}</span>
                )}
              </div>
            </div>
          </section>
        )
      )}

      {/* Similar Products */}
      <section className="space-y-5">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-stone-900">
              Similar Products
            </h2>
            <p className="mt-1 flex flex-wrap items-center gap-2 text-sm text-stone-600">
              <span>Live retrieval from</span>
              {similarQuery.data && <SourceBadge source={similarQuery.data.method_used} />}
            </p>
          </div>

          <div
            className="inline-flex rounded-xl border border-stone-200 bg-white p-1"
            role="group"
            aria-label="Similarity backend"
          >
            {SIM_METHODS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setMethod(opt.value)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  method === opt.value
                    ? "bg-teal-700 text-white"
                    : "text-stone-600 hover:text-stone-900"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {similarQuery.isLoading ? (
          <ProductGridSkeleton count={4} />
        ) : similarQuery.isError ? (
          <ErrorState
            title="Could not retrieve similar products"
            error={similarQuery.error}
            onRetry={() => similarQuery.refetch()}
          />
        ) : (similarQuery.data?.similar_products.length ?? 0) === 0 ? (
          <EmptyState
            title="No similar items returned"
            description="This product may have insufficient co-review data for Item-Item CF. Try switching to Content (FAISS)."
          />
        ) : (
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {similarQuery.data?.similar_products.map((sim) => (
              <ProductCard
                key={sim.product_id}
                productId={sim.product_id}
                title={sim.product_title}
                category={sim.inferred_category}
                imageUrl={sim.image_url}
                price={sim.price}
                averageRating={sim.average_rating}
                ratingNumber={sim.rating_number}
                badgeText={`#${sim.rank}`}
                scoreLabel={sim.score !== null ? sim.score.toFixed(3) : null}
              />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
