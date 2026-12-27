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

    return (await response.json()) as T;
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
