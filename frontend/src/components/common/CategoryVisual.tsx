import { getCategoryVisual } from "./categoryMeta";

export function CategoryVisual({
  category,
  size = "md",
  label,
}: {
  category: string | null | undefined;
  size?: "sm" | "md" | "lg";
  label?: string;
}) {
  const { bg, fg, border, Icon } = getCategoryVisual(category);
  const dims =
    size === "lg"
      ? "h-64 rounded-2xl"
      : size === "sm"
        ? "h-24 rounded-xl"
        : "h-40 rounded-xl";
  const iconSize = size === "lg" ? "h-12 w-12" : size === "sm" ? "h-6 w-6" : "h-9 w-9";

  return (
    <div
      className={`relative flex w-full flex-col items-center justify-center border ${bg} ${border} ${dims} px-4 text-center`}
      aria-hidden="true"
    >
      <Icon className={`${iconSize} ${fg} opacity-80`} strokeWidth={1.6} />
      <span
        className={`mt-2.5 text-[11px] font-medium uppercase tracking-wider ${fg} opacity-90`}
      >
        {label ?? category ?? "All Beauty"}
      </span>
    </div>
  );
}
