import { Link } from "react-router-dom";
import { ArrowRight, CheckCircle2, History, Server, Star, XCircle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  useReadiness,
  useRecommendations,
  useUserHistory,
} from "../hooks/useShopwiseQueries";
import { useUserProfile } from "../hooks/useUserProfile";
import { UserSwitcher } from "../components/recommendations/UserSwitcher";
import { ProductCard } from "../components/products/ProductCard";
import { EmptyState, ErrorState, ProductGridSkeleton } from "../components/common/States";
import { formatDate, formatPrice, formatRating } from "../utils/format";

export function DashboardPage() {
  const { userId, recentlyViewedIds } = useUserProfile();
  const readinessQuery = useReadiness();
  const historyQuery = useUserHistory(userId, 12);
  const recsQuery = useRecommendations({ userId, k: 4, includeScores: true });

  const categoryCounts = new Map<string, number>();
  for (const item of historyQuery.data?.items ?? []) {
    const cat = item.inferred_category ?? "Other";
    categoryCounts.set(cat, (categoryCounts.get(cat) ?? 0) + 1);
  }
  const historyChartData = Array.from(categoryCounts.entries()).map(([name, count]) => ({
    name,
    count,
  }));

  const components = readinessQuery.data
    ? [
        { label: "Candidate Generator", status: readinessQuery.data.candidate_generator },
        { label: "Ranking Model", status: readinessQuery.data.ranking_model },
        { label: "Feature Extractor", status: readinessQuery.data.feature_extractor },
        { label: "Product Catalog", status: readinessQuery.data.product_catalog },
        { label: "FAISS ANN Index", status: readinessQuery.data.ann_index },
      ]
    : [];

  return (
    <div className="space-y-8">
      <div className="border-b border-stone-200 pb-6">
        <h1 className="text-2xl font-bold tracking-tight text-stone-900">
          Personalized Dashboard
        </h1>
        <p className="mt-1 text-sm text-stone-600">
          Live snapshot of the active anonymous profile&apos;s training history, top picks, and
          backend engine readiness.
        </p>
      </div>

      <UserSwitcher />

      {/* Top stats + Engine health */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="rounded-2xl border border-stone-200 bg-white p-5">
          <div className="text-xs font-medium text-stone-500">Training Interactions</div>
          <div className="mt-2 text-3xl font-bold text-stone-900">
            {historyQuery.data?.total_interactions ?? "—"}
          </div>
          <p className="mt-1 text-xs text-stone-500">
            {historyQuery.data?.total_interactions === 0
              ? "Cold-start profile (uses popularity fallback)"
              : "Historical reviews from Amazon Reviews 2023"}
          </p>
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-5">
          <div className="text-xs font-medium text-stone-500">
            Recently Viewed (This Browser)
          </div>
          <div className="mt-2 text-3xl font-bold text-stone-900">
            {recentlyViewedIds.length}
          </div>
          <p className="mt-1 text-xs text-stone-500">
            Stored locally in your browser session only.
          </p>
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-5">
          <div className="flex items-center justify-between text-xs font-medium text-stone-500">
            <span>Backend Engine Status</span>
            <Server className="h-4 w-4 text-teal-700" />
          </div>
          <div className="mt-3 space-y-1.5">
            {components.length === 0 && (
              <p className="text-xs text-stone-400">Checking /ready endpoint...</p>
            )}
            {components.map((comp) => {
              const ok = comp.status === "ready";
              return (
                <div
                  key={comp.label}
                  className="flex items-center justify-between text-xs text-stone-700"
                >
                  <span>{comp.label}</span>
                  <span
                    className={`inline-flex items-center gap-1 font-medium ${ok ? "text-emerald-700" : "text-amber-700"}`}
                  >
                    {ok ? (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    ) : (
                      <XCircle className="h-3.5 w-3.5" />
                    )}
                    {comp.status}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Quick Top-4 Recommendations */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-stone-900">Top Picks For This Profile</h2>
          <Link
            to="/recommendations"
            className="inline-flex items-center gap-1 text-sm font-medium text-teal-700 hover:text-teal-900"
          >
            See full ranked list
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        {recsQuery.isLoading ? (
          <ProductGridSkeleton count={4} />
        ) : recsQuery.isError ? (
          <ErrorState
            title="Could not load recommendations"
            error={recsQuery.error}
            onRetry={() => recsQuery.refetch()}
          />
        ) : (
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {recsQuery.data?.recommendations.map((item) => (
              <ProductCard
                key={item.product_id}
                productId={item.product_id}
                title={item.product_title}
                category={item.inferred_category}
                imageUrl={item.image_url}
                price={item.price}
                averageRating={item.average_rating}
                ratingNumber={item.rating_number}
                badgeText={`#${item.rank}`}
              />
            ))}
          </div>
        )}
      </section>

      {/* Training History & Category Chart */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-stone-200 bg-white p-5 lg:col-span-7">
          <h2 className="flex items-center gap-2 text-base font-bold text-stone-900">
            <History className="h-4 w-4 text-teal-700" />
            Recent Historical Reviews
          </h2>
          {historyQuery.isLoading ? (
            <p className="mt-4 text-sm text-stone-400">Loading history...</p>
          ) : historyQuery.isError ? (
            <div className="mt-4">
              <ErrorState error={historyQuery.error} onRetry={() => historyQuery.refetch()} />
            </div>
          ) : (historyQuery.data?.items.length ?? 0) === 0 ? (
            <div className="mt-4">
              <EmptyState
                title="No training history"
                description="This user has zero interactions in the training split (cold-start)."
              />
            </div>
          ) : (
            <ul className="mt-4 divide-y divide-stone-100">
              {historyQuery.data!.items.map((entry, idx) => (
                <li
                  key={`${entry.product_id}-${idx}`}
                  className="flex items-center justify-between gap-4 py-3 text-sm"
                >
                  <div className="min-w-0">
                    <Link
                      to={`/products/${entry.product_id}`}
                      className="line-clamp-1 font-medium text-stone-900 hover:text-teal-700"
                    >
                      {entry.product_title || `Product ${entry.product_id}`}
                    </Link>
                    <p className="mt-0.5 text-xs text-stone-500">
                      {entry.inferred_category ?? "Other"} · {formatDate(entry.event_ts)}
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-3 text-xs">
                    <span className="text-stone-500">{formatPrice(entry.price)}</span>
                    {entry.rating !== null && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
                        <Star className="h-3 w-3 fill-amber-400 text-amber-400" />
                        {formatRating(entry.rating)}
                      </span>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-5 lg:col-span-5">
          <h2 className="text-base font-bold text-stone-900">History Category Mix</h2>
          <p className="mt-0.5 text-xs text-stone-500">
            Distribution of this profile&apos;s recent historical reviews.
          </p>
          {historyChartData.length === 0 ? (
            <p className="mt-8 text-center text-xs text-stone-400">
              No category history available yet.
            </p>
          ) : (
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={historyChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 16, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" />
                  <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={110}
                    tick={{ fontSize: 11, fill: "#44403c" }}
                  />
                  <Tooltip />
                  <Bar dataKey="count" fill="#0f766e" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
