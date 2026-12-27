import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { UserProfileProvider } from "../hooks/useUserProfile";
import { AppRoutes } from "../app/App";

function renderRoute(initialEntry: string) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <UserProfileProvider>
        <MemoryRouter initialEntries={[initialEntry]}>
          <AppRoutes />
        </MemoryRouter>
      </UserProfileProvider>
    </QueryClientProvider>,
  );
}

describe("ShopWise frontend routes", () => {
  it("loads trending products and categories on the landing page from the API", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/ready")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            candidate_generator: "ready",
            ranking_model: "ready",
            feature_extractor: "ready",
            product_catalog: "ready",
            ann_index: "ready",
            missing_artifacts: [],
            detail: null,
          }),
          { status: 200 },
        );
      }
      if (url.includes("/products/categories")) {
        return new Response(
          JSON.stringify({
            categories: [{ name: "Skin Care", product_count: 100 }],
            total_products: 100,
          }),
          { status: 200 },
        );
      }
      if (url.includes("/products/trending")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                product_id: 2001,
                source_item_id: "B001",
                product_title: "Botanical Cleansing Balm",
                inferred_category: "Skin Care",
                price: 29.99,
                average_rating: 4.8,
                rating_number: 240,
                rank: 1,
                popularity_score: 98.5,
              },
            ],
            category: null,
            count: 1,
          }),
          { status: 200 },
        );
      }
      if (url.includes("/users/sample")) {
        return new Response(
          JSON.stringify({
            users: [{ user_id: 1001, interaction_count: 5, segment: "active" }],
            total_training_users: 1,
            cold_start_example_user_id: 999999999999,
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ error: "not_found", message: "missing" }), {
        status: 404,
      });
    });

    renderRoute("/");

    await waitFor(() => {
      expect(screen.getByText("Botanical Cleansing Balm")).toBeInTheDocument();
    });
    expect(screen.getAllByText("Skin Care").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("Engine Ready")).toBeInTheDocument();
  });

  it("renders a graceful error state when the API is unavailable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));

    renderRoute("/discover");

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });
    expect(screen.getByText("Could not load catalog results")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
  });
});
