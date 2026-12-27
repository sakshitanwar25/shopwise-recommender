import { AlertCircle, RefreshCw, SearchX } from "lucide-react";
import { ApiError } from "../../api/client";

export function ProductGridSkeleton({ count = 8 }: { count?: number }) {
  return (
    <div
      className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4"
      aria-busy="true"
      aria-label="Loading products"
    >
      {Array.from({ length: count }).map((_, idx) => (
        <div
          key={idx}
          className="animate-pulse rounded-2xl border border-stone-200 bg-white p-4"
        >
          <div className="h-40 w-full rounded-xl bg-stone-100" />
          <div className="mt-4 h-3 w-1/3 rounded bg-stone-100" />
          <div className="mt-2 h-4 w-full rounded bg-stone-200" />
          <div className="mt-1.5 h-4 w-2/3 rounded bg-stone-200" />
          <div className="mt-4 flex items-center justify-between">
            <div className="h-4 w-16 rounded bg-stone-100" />
            <div className="h-4 w-12 rounded bg-stone-100" />
          </div>
        </div>
      ))}
    </div>
  );
}

export function ErrorState({
  title = "Something went wrong",
  error,
  onRetry,
}: {
  title?: string;
  error: unknown;
  onRetry?: () => void;
}) {
  const isApiErr = error instanceof ApiError;
  const message =
    error instanceof Error
      ? error.message
      : "An unexpected error occurred while contacting the ShopWise API.";

  return (
    <div
      role="alert"
      className="flex flex-col items-center justify-center rounded-2xl border border-rose-200 bg-rose-50/50 px-6 py-12 text-center"
    >
      <div className="flex h-12 w-12 items-center justify-center rounded-full bg-rose-100 text-rose-700">
        <AlertCircle className="h-6 w-6" />
      </div>
      <h3 className="mt-4 text-base font-semibold text-stone-900">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-stone-600">{message}</p>
      {isApiErr && error.requestId && (
        <p className="mt-2 font-mono text-xs text-stone-500">
          Request ID: {error.requestId}
        </p>
      )}
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-5 inline-flex items-center gap-2 rounded-lg bg-stone-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-stone-800"
        >
          <RefreshCw className="h-4 w-4" />
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-stone-300 bg-white px-6 py-12 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-full bg-stone-100 text-stone-500">
        <SearchX className="h-6 w-6" />
      </div>
      <h3 className="mt-4 text-base font-semibold text-stone-900">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-stone-600">{description}</p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}
