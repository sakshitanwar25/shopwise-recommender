import { Link } from "react-router-dom";
import { ArrowRight, Star } from "lucide-react";
import type { RecommendedProduct } from "../../types/api";
import { ProductImage } from "../common/ProductImage";
import { SourceBadge } from "../common/Badge";
import {
  buildExplanation,
  formatCount,
  formatPrice,
  formatRating,
} from "../../utils/format";

export function RecommendationCard({
  item,
  usedFallback,
  fallbackReason,
}: {
  item: RecommendedProduct;
  usedFallback: boolean;
  fallbackReason: string | null;
}) {
  const explanation = buildExplanation(item.sources, usedFallback, fallbackReason);

  return (
    <article className="flex flex-col rounded-2xl border border-stone-200 bg-white p-4 transition hover:border-teal-300 hover:shadow-sm">
      <div className="flex items-start gap-4">
        <Link to={`/products/${item.product_id}`} className="w-28 shrink-0">
          <ProductImage
            imageUrl={item.image_url}
            alt={item.product_title || `Product ${item.product_id}`}
            category={item.inferred_category}
            size="sm"
            label={`Rank #${item.rank}`}
          />
        </Link>

        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-teal-700">
              {item.inferred_category ?? "All Beauty"}
            </span>
            {item.score !== null && item.score !== undefined && (
              <span className="rounded-md bg-stone-100 px-2 py-0.5 font-mono text-[11px] font-medium text-stone-700">
                score: {item.score.toFixed(4)}
              </span>
            )}
          </div>

          <Link
            to={`/products/${item.product_id}`}
            className="mt-1 line-clamp-2 block text-sm font-semibold text-stone-900 hover:text-teal-800"
          >
            {item.product_title || `Product ${item.product_id}`}
          </Link>

          <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-stone-600">
            <span className="text-sm font-semibold text-stone-900">
              {formatPrice(item.price)}
            </span>
            {item.average_rating !== null && item.average_rating !== undefined && (
              <span className="inline-flex items-center gap-1">
                <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" />
                <span className="font-medium text-stone-800">
                  {formatRating(item.average_rating)}
                </span>
                <span className="text-stone-400">({formatCount(item.rating_number)})</span>
              </span>
            )}
          </div>

          {item.sources.length > 0 && (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {item.sources.map((source) => (
                <SourceBadge key={source} source={source} />
              ))}
            </div>
          )}
        </div>
      </div>

      <p className="mt-3 rounded-xl bg-stone-50 px-3 py-2 text-xs leading-relaxed text-stone-600">
        {explanation}
      </p>

      <div className="mt-3 flex items-center justify-between border-t border-stone-100 pt-2.5 text-xs">
        <span className="font-mono text-stone-400">ID {item.product_id}</span>
        <Link
          to={`/products/${item.product_id}`}
          className="inline-flex items-center gap-1 font-medium text-teal-700 hover:text-teal-900"
        >
          View details & similar
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>
    </article>
  );
}
