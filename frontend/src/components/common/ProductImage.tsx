import { useState } from "react";
import { CategoryVisual } from "./CategoryVisual";

export function ProductImage({
  imageUrl,
  alt,
  category,
  size = "md",
  label,
}: {
  imageUrl?: string | null;
  alt: string;
  category: string | null | undefined;
  size?: "sm" | "md" | "lg";
  label?: string;
}) {
  const [failed, setFailed] = useState(false);
  const dims =
    size === "lg"
      ? "h-72 rounded-2xl p-4"
      : size === "sm"
        ? "h-24 rounded-xl p-1.5"
        : "h-44 rounded-xl p-3";

  if (!imageUrl || failed) {
    return <CategoryVisual category={category} size={size} label={label} />;
  }

  return (
    <div
      className={`relative flex w-full items-center justify-center overflow-hidden border border-stone-200/80 bg-white ${dims}`}
    >
      <img
        src={imageUrl}
        alt={alt}
        loading="lazy"
        referrerPolicy="no-referrer"
        onError={() => setFailed(true)}
        className="h-full w-full object-contain transition duration-200 group-hover:scale-[1.03]"
      />
      {label && (
        <span className="absolute bottom-1.5 left-1.5 rounded bg-stone-900/75 px-1.5 py-0.5 text-[10px] font-medium text-white">
          {label}
        </span>
      )}
    </div>
  );
}
