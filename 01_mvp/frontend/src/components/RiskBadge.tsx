import { cn } from "@/lib/utils"
import { risk } from "@/lib/risk"
import { Badge } from "@/components/ui/badge"

export function RiskBadge({ level, showLabel = true }: { level: number; showLabel?: boolean }) {
  const r = risk(level)
  return (
    <Badge variant="outline" className={cn("gap-1.5 border", r.className)}>
      <span className="size-1.5 rounded-full" style={{ backgroundColor: r.color }} />
      {showLabel ? `Уровень ${level} · ${r.label}` : `Уровень ${level}`}
    </Badge>
  )
}
