export function formatPrice(price: number | null | undefined): string {
  if (price === null || price === undefined || !Number.isFinite(price)) {
    return "Price unavailable";
  }
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(price);
}

export function formatRating(rating: number | null | undefined): string {
  if (rating === null || rating === undefined || !Number.isFinite(rating)) {
    return "No rating";
  }
  return rating.toFixed(1);
}

export function formatCount(count: number | null | undefined): string {
  if (count === null || count === undefined || !Number.isFinite(count)) {
    return "0";
  }
  return new Intl.NumberFormat("en-US").format(count);
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(date);
}

const SOURCE_LABELS: Record<string, string> = {
  content_based: "Content Similarity",
  item_item_cf: "Item-Item CF",
  implicit_als: "Collaborative ALS",
  popularity: "Trending Popularity",
};

const SOURCE_SHORT_DESCRIPTIONS: Record<string, string> = {
  content_based: "matched your review history embeddings via FAISS ANN",
  item_item_cf: "frequently co-reviewed with items you liked",
  implicit_als: "predicted from latent collaborative user-item factors",
  popularity: "high time-decayed engagement across the catalog",
};

export function formatSourceLabel(source: string): string {
  return SOURCE_LABELS[source] ?? source.replaceAll("_", " ");
}

export function buildExplanation(
  sources: string[],
  usedFallback: boolean,
  fallbackReason: string | null,
): string {
  if (usedFallback) {
    return fallbackReason
      ? `Fallback recommendation (${fallbackReason.replaceAll("_", " ")}): ranked by time-decayed catalog popularity.`
      : "No prior interaction history found; showing popular beauty essentials.";
  }
  if (sources.length === 0) {
    return "Ranked by the ShopWise Learning-to-Rank model.";
  }
  const reasons = sources
    .map((src) => SOURCE_SHORT_DESCRIPTIONS[src])
    .filter(Boolean);
  if (reasons.length === 0) {
    return `Retrieved by ${sources.map(formatSourceLabel).join(" + ")} and ordered by the Learning-to-Rank model.`;
  }
  return `Retrieved because it is ${reasons.join(" and ")}.`;
}

export function parsePositiveUserId(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) {
    return null;
  }
  return parsed;
}
