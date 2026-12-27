import type { ReactNode } from "react";
import { formatSourceLabel } from "../../utils/format";

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "brand" | "amber" | "indigo" | "rose";
}) {
  const styles: Record<string, string> = {
    neutral: "bg-stone-100 text-stone-700 border-stone-200",
    brand: "bg-teal-50 text-teal-800 border-teal-200",
    amber: "bg-amber-50 text-amber-800 border-amber-200",
    indigo: "bg-indigo-50 text-indigo-800 border-indigo-200",
    rose: "bg-rose-50 text-rose-800 border-rose-200",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${styles[tone]}`}
    >
      {children}
    </span>
  );
}

export function SourceBadge({ source }: { source: string }) {
  const toneMap: Record<string, "brand" | "amber" | "indigo" | "rose" | "neutral"> = {
    content_based: "brand",
    implicit_als: "indigo",
    item_item_cf: "rose",
    popularity: "amber",
  };
  return <Badge tone={toneMap[source] ?? "neutral"}>{formatSourceLabel(source)}</Badge>;
}
