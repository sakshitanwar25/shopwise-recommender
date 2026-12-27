import { BrowserRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { UserProfileProvider } from "../hooks/useUserProfile";
import { Layout } from "../components/layout/Layout";
import { HomePage } from "../pages/HomePage";
import { DiscoverPage } from "../pages/DiscoverPage";
import { ProductDetailPage } from "../pages/ProductDetailPage";
import { RecommendationsPage } from "../pages/RecommendationsPage";
import { DashboardPage } from "../pages/DashboardPage";
import { EmptyState } from "../components/common/States";
import { Link } from "react-router-dom";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/discover" element={<DiscoverPage />} />
        <Route path="/products/:productId" element={<ProductDetailPage />} />
        <Route path="/recommendations" element={<RecommendationsPage />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route
          path="*"
          element={
            <EmptyState
              title="Page not found"
              description="The route you requested does not exist."
              action={
                <Link
                  to="/"
                  className="rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white hover:bg-teal-800"
                >
                  Go Home
                </Link>
              }
            />
          }
        />
      </Routes>
    </Layout>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <UserProfileProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </UserProfileProvider>
    </QueryClientProvider>
  );
}
