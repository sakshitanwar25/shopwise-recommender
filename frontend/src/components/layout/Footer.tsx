import { Link } from "react-router-dom";
import { Sparkles } from "lucide-react";

export function Footer() {
  return (
    <footer className="mt-20 border-t border-stone-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-8 md:grid-cols-4">
          <div className="md:col-span-2">
            <div className="flex items-center gap-2 text-base font-semibold text-stone-900">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-700 text-white">
                <Sparkles className="h-3.5 w-3.5" />
              </span>
              ShopWise Recommender
            </div>
            <p className="mt-3 max-w-md text-sm leading-relaxed text-stone-600">
              End-to-end personalized product discovery powered by Amazon Reviews 2023
              (All_Beauty), multi-source candidate generation, FAISS HNSW retrieval, and
              Learning-to-Rank serving via FastAPI.
            </p>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
              Explore
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-stone-600">
              <li>
                <Link to="/discover" className="hover:text-teal-700">
                  Product Discovery
                </Link>
              </li>
              <li>
                <Link to="/recommendations" className="hover:text-teal-700">
                  Personalized Picks
                </Link>
              </li>
              <li>
                <Link to="/dashboard" className="hover:text-teal-700">
                  User Dashboard
                </Link>
              </li>
            </ul>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
              Architecture
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-stone-600">
              <li>Phase 5 Multi-Source Retrieval</li>
              <li>Phase 6 Learning-to-Rank</li>
              <li>Phase 8 FAISS HNSW + Prometheus</li>
            </ul>
          </div>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-2 border-t border-stone-100 pt-6 text-xs text-stone-500 sm:flex-row sm:items-center">
          <p>Data source: McAuley Lab Amazon Reviews 2023 — All_Beauty subset.</p>
          <p>Portfolio demonstration • No real payments or user accounts.</p>
        </div>
      </div>
    </footer>
  );
}
