import type { ErrorResponseBody } from "../types/api";

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

const rawTimeout = Number(import.meta.env.VITE_API_TIMEOUT_MS ?? 15000);
export const API_TIMEOUT_MS =
  Number.isFinite(rawTimeout) && rawTimeout > 0 ? rawTimeout : 15000;

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;

  constructor(
    message: string,
    status: number,
    code = "api_error",
    requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }

  get isNetworkError(): boolean {
    return this.status === 0;
  }

  get isTimeout(): boolean {
    return this.code === "timeout";
  }

  get isNotFound(): boolean {
    return this.status === 404;
  }

  get isUnavailable(): boolean {
    return this.status === 503 || this.status === 0;
  }
}

const INT64_ID_PATTERN =
  /"(product_id|user_id|cold_start_example_user_id)"\s*:\s*(\d+)(?=\s*[,}\]])/g;

/**
 * Quote 64-bit integer ID fields before JSON.parse so JavaScript's IEEE-754
 * Number (max 2^53 - 1) never rounds the trailing digits of 19-digit IDs.
 */
export function parsePreservingInt64Ids(rawJson: string): unknown {
  const safeJson = rawJson.replace(INT64_ID_PATTERN, '"$1":"$2"');
  return JSON.parse(safeJson);
}

export async function apiRequest<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs: number = API_TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);

  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
      signal: controller.signal,
    });

    if (!response.ok) {
      let body: ErrorResponseBody | null = null;
      try {
        body = (await response.json()) as ErrorResponseBody;
      } catch {
        body = null;
      }
      throw new ApiError(
        body?.message ?? `Request failed with status ${response.status}`,
        response.status,
        body?.error ?? "http_error",
        body?.request_id ?? response.headers.get("X-Request-ID"),
      );
    }

    return parsePreservingInt64Ids(await response.text()) as T;
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
        0,
        "timeout",
      );
    }
    throw new ApiError(
      "Unable to reach the ShopWise recommendation API. Confirm the backend is running.",
      0,
      "network_error",
    );
  } finally {
    window.clearTimeout(timeoutId);
  }
}
