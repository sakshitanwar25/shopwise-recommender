import {
  Droplets,
  Eye,
  Flower2,
  Palette,
  Scissors,
  Sparkles,
  SprayCan,
  Star,
  Tag,
  Wand2,
} from "lucide-react";

export interface CategoryVisualConfig {
  bg: string;
  fg: string;
  border: string;
  Icon: typeof Sparkles;
}

const CATEGORY_MAP: Record<string, CategoryVisualConfig> = {
  "Skin Care": {
    bg: "bg-teal-50",
    fg: "text-teal-700",
    border: "border-teal-100",
    Icon: Droplets,
  },
  "Hair Care & Styling": {
    bg: "bg-amber-50",
    fg: "text-amber-700",
    border: "border-amber-100",
    Icon: Scissors,
  },
  Makeup: {
    bg: "bg-rose-50",
    fg: "text-rose-700",
    border: "border-rose-100",
    Icon: Palette,
  },
  "Eye Makeup": {
    bg: "bg-indigo-50",
    fg: "text-indigo-700",
    border: "border-indigo-100",
    Icon: Eye,
  },
  "Fragrance & Deodorants": {
    bg: "bg-violet-50",
    fg: "text-violet-700",
    border: "border-violet-100",
    Icon: Flower2,
  },
  "Nail Care": {
    bg: "bg-pink-50",
    fg: "text-pink-700",
    border: "border-pink-100",
    Icon: Sparkles,
  },
  "Beauty Tools & Accessories": {
    bg: "bg-stone-100",
    fg: "text-stone-700",
    border: "border-stone-200",
    Icon: Wand2,
  },
  "Personal Care": {
    bg: "bg-sky-50",
    fg: "text-sky-700",
    border: "border-sky-100",
    Icon: SprayCan,
  },
  "Hair Removal": {
    bg: "bg-emerald-50",
    fg: "text-emerald-700",
    border: "border-emerald-100",
    Icon: Star,
  },
};

const DEFAULT_VISUAL: CategoryVisualConfig = {
  bg: "bg-stone-100",
  fg: "text-stone-600",
  border: "border-stone-200",
  Icon: Tag,
};

export function getCategoryVisual(category: string | null | undefined): CategoryVisualConfig {
  if (!category) return DEFAULT_VISUAL;
  return CATEGORY_MAP[category] ?? DEFAULT_VISUAL;
}
