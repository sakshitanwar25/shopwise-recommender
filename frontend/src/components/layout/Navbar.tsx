import { useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { Menu, Search, Sparkles, X } from "lucide-react";
import { useReadiness } from "../../hooks/useShopwiseQueries";
import { useUserProfile } from "../../hooks/useUserProfile";

const NAV_LINKS = [
  { to: "/", label: "Home", end: true },
  { to: "/discover", label: "Discover", end: false },
  { to: "/recommendations", label: "For You", end: false },
  { to: "/dashboard", label: "Dashboard", end: false },
];

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const navigate = useNavigate();
  const { data: readiness, isError } = useReadiness();
  const { userId } = useUserProfile();

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = searchTerm.trim();
    navigate(trimmed ? `/discover?q=${encodeURIComponent(trimmed)}` : "/discover");
    setMenuOpen(false);
  };

  const isReady = readiness?.status === "ready" && !isError;

  return (
    <header className="sticky top-0 z-40 border-b border-stone-200/80 bg-white/95 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <Link
          to="/"
          className="flex shrink-0 items-center gap-2 text-lg font-semibold tracking-tight text-stone-900"
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-700 text-white">
            <Sparkles className="h-4 w-4" />
          </span>
          <span>ShopWise</span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex" aria-label="Main navigation">
          {NAV_LINKS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                  isActive
                    ? "bg-teal-50 text-teal-800"
                    : "text-stone-600 hover:bg-stone-100 hover:text-stone-900"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <form onSubmit={handleSearch} className="hidden max-w-xs flex-1 sm:flex">
          <div className="relative w-full">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Search beauty products..."
              aria-label="Search beauty products"
              className="w-full rounded-lg border border-stone-200 bg-stone-50 py-1.5 pl-9 pr-3 text-sm text-stone-900 placeholder:text-stone-400 focus:border-teal-600 focus:bg-white focus:outline-none"
            />
          </div>
        </form>

        <div className="hidden items-center gap-3 lg:flex">
          <span
            className="inline-flex items-center gap-1.5 rounded-full border border-stone-200 bg-stone-50 px-2.5 py-1 text-xs font-medium text-stone-600"
            title={
              isReady
                ? `API ready (ANN: ${readiness.ann_index})`
                : "Recommendation API unavailable or loading"
            }
          >
            <span
              className={`h-2 w-2 rounded-full ${isReady ? "bg-emerald-500" : "bg-amber-500"}`}
            />
            {isReady ? "Engine Ready" : "Checking API"}
          </span>
          {userId && (
            <Link
              to="/recommendations"
              className="rounded-lg border border-stone-200 px-2.5 py-1 font-mono text-xs text-stone-600 hover:border-teal-600 hover:text-teal-800"
              title="Active anonymous demo user ID"
            >
              ID: {String(userId).slice(-6)}
            </Link>
          )}
        </div>

        <button
          type="button"
          className="inline-flex items-center justify-center rounded-lg p-2 text-stone-600 hover:bg-stone-100 md:hidden"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-expanded={menuOpen}
          aria-label="Toggle navigation menu"
        >
          {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {menuOpen && (
        <div className="border-t border-stone-200 bg-white px-4 pb-4 pt-3 md:hidden">
          <form onSubmit={handleSearch} className="mb-3 flex sm:hidden">
            <div className="relative w-full">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400" />
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search beauty products..."
                aria-label="Search beauty products"
                className="w-full rounded-lg border border-stone-200 bg-stone-50 py-2 pl-9 pr-3 text-sm"
              />
            </div>
          </form>
          <div className="flex flex-col gap-1">
            {NAV_LINKS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setMenuOpen(false)}
                className={({ isActive }) =>
                  `rounded-lg px-3 py-2 text-sm font-medium ${
                    isActive ? "bg-teal-50 text-teal-800" : "text-stone-700 hover:bg-stone-100"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </div>
        </div>
      )}
    </header>
  );
}
