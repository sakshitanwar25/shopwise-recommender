import { Link } from "react-router-dom";
import { Star } from "lucide-react";
import { ProductImage } from "../common/ProductImage";
import { formatCount, formatPrice, formatRating } from "../../utils/format";

export interface ProductCardProps {
  productId: string;
  title: string | null;
  category: string | null;
  imageUrl?: string | null;
  price?: number | null;
  averageRating?: number | null;
  ratingNumber?: number | null;
  badgeText?: string | null;
  scoreLabel?: string | null;
}

export function ProductCard({
  productId,
  title,
  category,
  imageUrl,
  price,
  averageRating,
  ratingNumber,
  badgeText,
  scoreLabel,
}: ProductCardProps) {
  const displayTitle = title || `Product ${productId}`;
  return (
    <Link
      to={`/products/${productId}`}
      className="group flex flex-col rounded-2xl border border-stone-200 bg-white p-4 transition hover:-translate-y-0.5 hover:border-teal-300 hover:shadow-sm"
    >
      <div className="relative">
        <ProductImage
          imageUrl={imageUrl}
          alt={displayTitle}
          category={category}
          size="md"
        />
        {badgeText && (
          <span className="absolute left-2.5 top-2.5 rounded-full bg-white/95 px-2.5 py-0.5 text-[11px] font-semibold text-stone-800 shadow-sm">
            {badgeText}
          </span>
        )}
        {scoreLabel && (
          <span className="absolute right-2.5 top-2.5 rounded-full bg-teal-700 px-2.5 py-0.5 text-[11px] font-medium text-white">
            {scoreLabel}
          </span>
        )}
      </div>

      <div className="mt-3.5 flex flex-1 flex-col">
        <p className="text-xs font-medium text-teal-700">
          {category ?? "All Beauty"}
        </p>
        <h3 className="mt-1 line-clamp-2 text-sm font-semibold leading-snug text-stone-900 group-hover:text-teal-800">
          {displayTitle}
        </h3>

        <div className="mt-auto flex items-center justify-between gap-2 pt-3.5 text-sm">
          <span
            className={`font-semibold ${price !== null && price !== undefined ? "text-stone-900" : "text-xs font-normal text-stone-400"}`}
          >
            {formatPrice(price)}
          </span>

          {averageRating !== null && averageRating !== undefined ? (
            <span className="inline-flex items-center gap-1 text-xs text-stone-600">
              <Star className="h-3.5 w-3.5 fill-amber-400 text-amber-400" aria-hidden="true" />
              <span className="font-medium text-stone-800">{formatRating(averageRating)}</span>
              {ratingNumber !== null && ratingNumber !== undefined && (
                <span className="text-stone-400">({formatCount(ratingNumber)})</span>
              )}
            </span>
          ) : (
            <span className="text-xs text-stone-400">No rating</span>
          )}
        </div>
      </div>
    </Link>
  );
}
