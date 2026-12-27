import { describe, expect, it } from "vitest";
import {
  buildExplanation,
  formatCount,
  formatPrice,
  formatRating,
  parsePositiveUserId,
} from "../utils/format";

describe("format utilities", () => {
  it("formats prices honestly when missing", () => {
    expect(formatPrice(19.99)).toBe("$19.99");
    expect(formatPrice(null)).toBe("Price unavailable");
    expect(formatPrice(undefined)).toBe("Price unavailable");
  });

  it("formats ratings and counts", () => {
    expect(formatRating(4.76)).toBe("4.8");
    expect(formatRating(null)).toBe("No rating");
    expect(formatCount(112565)).toBe("112,565");
  });

  it("validates positive integer user IDs strictly", () => {
    expect(parsePositiveUserId("1001")).toBe(1001);
    expect(parsePositiveUserId("0")).toBeNull();
    expect(parsePositiveUserId("-5")).toBeNull();
    expect(parsePositiveUserId("abc")).toBeNull();
    expect(parsePositiveUserId("12.3")).toBeNull();
  });

  it("builds truthful explanations from real sources and fallback flags", () => {
    expect(buildExplanation(["content_based"], false, null)).toContain("FAISS ANN");
    expect(buildExplanation([], true, "no_history")).toContain("no history");
  });
});
