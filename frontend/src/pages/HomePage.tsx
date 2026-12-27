import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Cpu,
  Layers,
  Search,
  Sparkles,
  Zap,
} from "lucide-react";
import { useCategories, useTrendingProducts } from "../hooks/useShopwiseQueries";
import { ProductCard } from "../components/products/ProductCard";
import { ErrorState, ProductGridSkeleton } from "../components/common/States";
import { getCategoryVisual } from "../components/common/categoryMeta";
import { formatCount } from "../utils/format";

const PIPELINE_STEPS = [
  {
    icon: Layers,
    title: "Multi-Source Retrieval",
    description:
      "Combines Popularity, Content-Based (MiniLM embeddings), Item-Item CF, and Implicit ALS candidates with RRF fusion.",
  },
  {
    icon: Zap,
    title: "FAISS HNSW Vector Search",
    description:
      "Sub-10 ms approximate nearest-neighbor retrieval across 112,565 beauty products with 0.9940 Recall@10.",
  },
  {
    icon: Cpu,
    title: "Learning-to-Rank",
    description:
      "Re-ranks candidates using leakage-safe user, item, metadata, and affinity features for personalized Top-K picks.",
  },
];

export function HomePage() {
  const [heroQuery, setHeroQuery] = useState("");
  const navigate = useNavigate();
  const categoriesQuery = useCategories();
  const trendingQuery = useTrendingProducts(8);

  const handleHeroSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = heroQuery.trim();
    navigate(trimmed ? `/discover?q=${encodeURIComponent(trimmed)}` : "/discover");
  };

  return (
    <div className="space-y-16">
      {/* Hero */}
      <section className="overflow-hidden rounded-3xl border border-stone-200 bg-white px-6 py-12 sm:px-12 sm:py-16">
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800">
            <Sparkles className="h-3.5 w-3.5" />
            AI-Powered Beauty Discovery · Amazon Reviews 2023
          </div>
          <h1 className="mt-5 text-3xl font-bold tracking-tight text-stone-900 sm:text-5xl">
            Discover beauty products tailored to how you actually shop.
          </h1>
          <p className="mt-4 max-w-2xl text-base leading-relaxed text-stone-600 sm:text-lg">
            Search and explore the real All_Beauty catalog powered by ShopWise&apos;s FastAPI
            engine—combining FAISS vector retrieval, collaborative filtering, and
            Learning-to-Rank in real time.
          </p>

          <form
            onSubmit={handleHeroSearch}
            className="mt-8 flex max-w-xl flex-col gap-3 sm:flex-row"
          >
            <div className="relative flex-1">
              <Search
                className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400"
                aria-hidden="true"
              />
              <input
                type="search"
                value={heroQuery}
                onChange={(e) => setHeroQuery(e.target.value)}
                placeholder="Search serums, shampoo, fragrance, nail care..."
                aria-label="Search the product catalog"
                className="w-full rounded-xl border border-stone-300 bg-stone-50 py-3 pl-10 pr-4 text-sm text-stone-900 placeholder:text-stone-400 focus:border-teal-600 focus:bg-white focus:outline-none"
              />
            </div>
            <button
              type="submit"
              className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-teal-700 px-6 py-3 text-sm font-semibold text-white transition hover:bg-teal-800"
            >
              Search Catalog
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <div className="mt-6 flex flex-wrap items-center gap-4 text-sm">
            <Link
              to="/recommendations"
              className="inline-flex items-center gap-1.5 font-semibold text-teal-700 hover:text-teal-900"
            >
              Open Personalized Picks
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/discover"
              className="font-medium text-stone-600 hover:text-stone-900"
            >
              Browse All Products
            </Link>
          </div>
        </div>
      </section>

      {/* Featured Categories */}
      <section>
        <div className="flex items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-stone-900">
              Shop by Category
            </h2>
            <p className="mt-1 text-sm text-stone-600">
              {categoriesQuery.data
                ? `${formatCount(categoriesQuery.data.total_products)} catalog items organized across ${categoriesQuery.data.categories.length} validated categories.`
                : "Categories loaded directly from the ShopWise catalog API."}
            </p>
          </div>
          <Link
            to="/discover"
            className="hidden items-center gap-1 text-sm font-medium text-teal-700 hover:text-teal-900 sm:inline-flex"
          >
            View all
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        {categoriesQuery.isError ? (
          <div className="mt-5">
            <ErrorState
              title="Unable to load categories"
              error={categoriesQuery.error}
              onRetry={() => categoriesQuery.refetch()}
            />
          </div>
        ) : (
          <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
            {(categoriesQuery.data?.categories ?? []).slice(0, 10).map((cat) => {
              const { bg, fg, border, Icon } = getCategoryVisual(cat.name);
              return (
                <Link
                  key={cat.name}
                  to={`/discover?category=${encodeURIComponent(cat.name)}`}
                  className={`flex items-center gap-3 rounded-2xl border ${border} bg-white p-3.5 transition hover:-translate-y-0.5 hover:border-teal-300 hover:shadow-sm`}
                >
                  <span
                    className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${bg} ${fg}`}
                  >
                    <Icon className="h-5 w-5" strokeWidth={1.7} />
                  </span>
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold text-stone-900">
                      {cat.name}
                    </div>
                    <div className="text-[11px] text-stone-500">
                      {formatCount(cat.product_count)} items
                    </div>
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </section>

      {/* Trending Products (Real PopularityRecommender Output) */}
      <section>
        <div className="flex items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-stone-900">
              Trending Essentials
            </h2>
            <p className="mt-1 text-sm text-stone-600">
              Live output from ShopWise&apos;s time-decayed PopularityRecommender fitted on
              training interactions.
            </p>
          </div>
          <Link
            to="/discover?sort=rating_count"
            className="inline-flex items-center gap-1 text-sm font-medium text-teal-700 hover:text-teal-900"
          >
            Explore catalog
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="mt-5">
          {trendingQuery.isLoading ? (
            <ProductGridSkeleton count={8} />
          ) : trendingQuery.isError ? (
            <ErrorState
              title="Trending products unavailable"
              error={trendingQuery.error}
              onRetry={() => trendingQuery.refetch()}
            />
          ) : (
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
              {trendingQuery.data?.items.map((item) => (
                <ProductCard
                  key={item.product_id}
                  productId={item.product_id}
                  title={item.product_title}
                  category={item.inferred_category}
                  imageUrl={item.image_url}
                  price={item.price}
                  averageRating={item.average_rating}
                  ratingNumber={item.rating_number}
                  badgeText={`#${item.rank} Trending`}
                />
              ))}
            </div>
          )}
        </div>
      </section>

      {/* How ShopWise Works */}
      <section className="rounded-3xl border border-stone-200 bg-white p-6 sm:p-10">
        <div className="max-w-2xl">
          <h2 className="text-xl font-bold tracking-tight text-stone-900">
            Inside the Recommendation Engine
          </h2>
          <p className="mt-1.5 text-sm text-stone-600">
            Every recommendation is served live from the FastAPI backend—never hardcoded mock
            lists.
          </p>
        </div>
        <div className="mt-6 grid grid-cols-1 gap-5 md:grid-cols-3">
          {PIPELINE_STEPS.map(({ icon: Icon, title, description }) => (
            <div
              key={title}
              className="rounded-2xl border border-stone-200 bg-[#faf9f7] p-5"
            >
              <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-50 text-teal-700">
                <Icon className="h-5 w-5" />
              </span>
              <h3 className="mt-4 text-sm font-semibold text-stone-900">{title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-stone-600">{description}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
