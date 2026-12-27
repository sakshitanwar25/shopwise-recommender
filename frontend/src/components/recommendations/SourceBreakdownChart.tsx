import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RecommendedProduct } from "../../types/api";
import { formatSourceLabel } from "../../utils/format";

export function SourceBreakdownChart({ items }: { items: RecommendedProduct[] }) {
  const counts = new Map<string, number>();
  for (const item of items) {
    for (const src of item.sources) {
      counts.set(src, (counts.get(src) ?? 0) + 1);
    }
  }
  const data = Array.from(counts.entries())
    .map(([source, count]) => ({
      name: formatSourceLabel(source),
      count,
    }))
    .sort((a, b) => b.count - a.count);

  if (data.length === 0) {
    return null;
  }

  return (
    <div className="rounded-2xl border border-stone-200 bg-white p-5">
      <h3 className="text-sm font-semibold text-stone-900">Candidate Source Attribution</h3>
      <p className="mt-0.5 text-xs text-stone-500">
        Count of returned recommendations contributed by each Phase 5 retrieval source (items may
        appear in multiple sources).
      </p>
      <div className="mt-4 h-52 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" />
            <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#57534e" }} />
            <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#57534e" }} />
            <Tooltip
              contentStyle={{
                borderRadius: "0.75rem",
                borderColor: "#e7e5e4",
                fontSize: "12px",
              }}
            />
            <Bar dataKey="count" fill="#0f766e" radius={[6, 6, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
