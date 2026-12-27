import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { ProductCard } from "../components/products/ProductCard";

describe("ProductCard", () => {
  it("renders title, category, price, and rating accurately", () => {
    render(
      <MemoryRouter>
        <ProductCard
          productId="2001"
          title="Hydrating Vitamin C Serum"
          category="Skin Care"
          price={24.5}
          averageRating={4.7}
          ratingNumber={128}
          badgeText="#1 Trending"
        />
      </MemoryRouter>,
    );

    expect(screen.getByText("Hydrating Vitamin C Serum")).toBeInTheDocument();
    expect(screen.getByText("$24.50")).toBeInTheDocument();
    expect(screen.getByText("4.7")).toBeInTheDocument();
    expect(screen.getByText("(128)")).toBeInTheDocument();
    expect(screen.getByText("#1 Trending")).toBeInTheDocument();
    expect(screen.getByRole("link")).toHaveAttribute("href", "/products/2001");
  });

  it("shows honest fallbacks when price or rating are missing", () => {
    render(
      <MemoryRouter>
        <ProductCard
          productId="2002"
          title="Argan Hair Oil"
          category="Hair Care & Styling"
          price={null}
          averageRating={null}
        />
      </MemoryRouter>,
    );

    expect(screen.getByText("Price unavailable")).toBeInTheDocument();
    expect(screen.getByText("No rating")).toBeInTheDocument();
  });
});
