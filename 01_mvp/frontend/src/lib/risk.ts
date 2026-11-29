export const RISK = {
  1: {
    label: "Низкий",
    short: "1",
    color: "#16a34a",
    className: "border-emerald-200 bg-emerald-50 text-emerald-950",
  },
  2: {
    label: "Умеренный",
    short: "2",
    color: "#65a30d",
    className: "border-lime-200 bg-lime-50 text-lime-950",
  },
  3: {
    label: "Повышенный",
    short: "3",
    color: "#ca8a04",
    className: "border-yellow-200 bg-yellow-50 text-yellow-950",
  },
  4: {
    label: "Высокий",
    short: "4",
    color: "#ea580c",
    className: "border-orange-200 bg-orange-50 text-orange-950",
  },
  5: {
    label: "Критический",
    short: "5",
    color: "#dc2626",
    className: "border-red-200 bg-red-50 text-red-950",
  },
} as const

export function risk(level: number) {
  return RISK[(level as keyof typeof RISK) ?? 1] ?? RISK[1]
}

export const pct = (value: number) => `${Math.round(value * 100)}%`
