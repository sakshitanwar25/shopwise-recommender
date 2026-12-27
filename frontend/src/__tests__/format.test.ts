import { describe, expect, it } from "vitest";
import { parsePreservingInt64Ids } from "../api/client";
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

  it("validates positive integer IDs including 19-digit int64 values", () => {
    expect(parsePositiveUserId("1001")).toBe("1001");
    expect(parsePositiveUserId("6193351555544392123")).toBe("6193351555544392123");
    expect(parsePositiveUserId("1011156936986804943")).toBe("1011156936986804943");
    expect(parsePositiveUserId("0")).toBeNull();
    expect(parsePositiveUserId("-5")).toBeNull();
    expect(parsePositiveUserId("abc")).toBeNull();
    expect(parsePositiveUserId("12.3")).toBeNull();
  });

  it("preserves exact 64-bit integer IDs during JSON parsing", () => {
    const parsed = parsePreservingInt64Ids(
      '{"product_id":6193351555544392123,"user_id":1011156936986804943,"price":19.99}',
    ) as { product_id: string; user_id: string; price: number };
    expect(parsed.product_id).toBe("6193351555544392123");
    expect(parsed.user_id).toBe("1011156936986804943");
    expect(parsed.price).toBe(19.99);
  });

  it("builds truthful explanations from real sources and fallback flags", () => {
    expect(buildExplanation(["content_based"], false, null)).toContain("FAISS ANN");
    expect(buildExplanation([], true, "no_history")).toContain("no history");
  });
});
