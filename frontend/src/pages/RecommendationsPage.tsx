import { useState } from "react";
import { AlertTriangle, Clock, Sparkles } from "lucide-react";
import { useCategories, useRecommendations } from "../hooks/useShopwiseQueries";
import { useUserProfile } from "../hooks/useUserProfile";
import { UserSwitcher } from "../components/recommendations/UserSwitcher";
import { RecommendationCard } from "../components/recommendations/RecommendationCard";
import { SourceBreakdownChart } from "../components/recommendations/SourceBreakdownChart";
import { EmptyState, ErrorState, ProductGridSkeleton } from "../components/common/States";

export function RecommendationsPage() {
  const { userId } = useUserProfile();
  const [k, setK] = useState(12);
  const [category, setCategory] = useState<string>("");
  const [excludeSeen, setExcludeSeen] = useState(true);
  const [includeScores, setIncludeScores] = useState(true);

  const categoriesQuery = useCategories();
  const recsQuery = useRecommendations({
    userId,
    k,
    excludeSeen,
    category: category || null,
    includeScores,
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 border-b border-stone-200 pb-6 md:flex-row md:items-end">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-teal-700">
            <Sparkles className="h-3.5 w-3.5" />
            Phase 5 + Phase 6 Live Engine
          </div>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-stone-900">
            Personalized Recommendations
          </h1>
          <p className="mt-1 text-sm text-stone-600">
            Multi-source candidate generation fused via RRF and re-ranked by the Learning-to-Rank
            model.
          </p>
        </div>

        {recsQuery.data && (
          <div className="inline-flex items-center gap-2 rounded-xl border border-stone-200 bg-white px-3.5 py-2 text-xs text-stone-700">
            <Clock className="h-4 w-4 text-teal-700" />
            <span>
              Backend latency:{" "}
              <strong className="font-mono text-stone-900">
                {recsQuery.data.latency_ms.toFixed(1)} ms
              </strong>
            </span>
          </div>
        )}
      </div>

      <UserSwitcher />

      {/* Inference Controls */}
      <section className="flex flex-wrap items-center gap-4 rounded-2xl border border-stone-200 bg-white p-4 text-xs">
        <label className="flex items-center gap-2 font-medium text-stone-700">
          Results (K)
          <select
            value={k}
            onChange={(e) => setK(Number(e.target.value))}
            className="rounded-lg border border-stone-300 bg-stone-50 px-2.5 py-1.5 text-stone-900"
          >
            {[6, 10, 12, 20, 30].map((val) => (
              <option key={val} value={val}>
                Top {val}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-center gap-2 font-medium text-stone-700">
          Category
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="rounded-lg border border-stone-300 bg-stone-50 px-2.5 py-1.5 text-stone-900"
          >
            <option value="">All Categories</option>
            {(categoriesQuery.data?.categories ?? []).map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </label>

        <label className="inline-flex cursor-pointer items-center gap-2 font-medium text-stone-700">
          <input
            type="checkbox"
            checked={excludeSeen}
            onChange={(e) => setExcludeSeen(e.target.checked)}
            className="h-4 w-4 rounded border-stone-300 accent-teal-700"
          />
          Exclude seen items
        </label>

        <label className="inline-flex cursor-pointer items-center gap-2 font-medium text-stone-700">
          <input
            type="checkbox"
            checked={includeScores}
            onChange={(e) => setIncludeScores(e.target.checked)}
            className="h-4 w-4 rounded border-stone-300 accent-teal-700"
          />
          Show ranker scores
        </label>
      </section>

      {recsQuery.data?.used_fallback && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">Cold-Start / Popularity Fallback Active</p>
            <p className="mt-0.5 text-xs text-amber-800">
              Reason: <span className="font-mono">{recsQuery.data.fallback_reason ?? "no_history"}</span>.
              Showing time-decayed catalog popularity until this user has interaction history.
            </p>
          </div>
        </div>
      )}

      {userId === null ? (
        <EmptyState
          title="Select a user ID to generate recommendations"
          description="Pick an anonymous dataset user above or enter a positive numeric user ID."
        />
      ) : recsQuery.isLoading ? (
        <ProductGridSkeleton count={6} />
      ) : recsQuery.isError ? (
        <ErrorState
          title="Unable to fetch personalized recommendations"
          error={recsQuery.error}
          onRetry={() => recsQuery.refetch()}
        />
      ) : (recsQuery.data?.recommendations.length ?? 0) === 0 ? (
        <EmptyState
          title="No recommendations returned"
          description="Try removing the category filter or unchecking Exclude seen items."
        />
      ) : (
        <div className="space-y-6">
          <SourceBreakdownChart items={recsQuery.data!.recommendations} />

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {recsQuery.data!.recommendations.map((item) => (
              <RecommendationCard
                key={item.product_id}
                item={item}
                usedFallback={recsQuery.data!.used_fallback}
                fallbackReason={recsQuery.data!.fallback_reason}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
