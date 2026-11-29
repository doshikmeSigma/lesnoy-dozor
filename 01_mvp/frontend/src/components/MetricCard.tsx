import type { LucideIcon } from "lucide-react"
import { Card, CardContent } from "@/components/ui/card"
import { cn } from "@/lib/utils"

export function MetricCard({
  label,
  value,
  note,
  icon: Icon,
  accent,
}: {
  label: string
  value: string
  note?: string
  icon: LucideIcon
  accent?: string
}) {
  return (
    <Card>
      <CardContent className="flex items-start justify-between gap-3 p-5">
        <div className="space-y-1">
          <div className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{label}</div>
          <div className="text-2xl font-semibold tracking-tight text-foreground">{value}</div>
          {note && <div className="text-xs text-muted-foreground">{note}</div>}
        </div>
        <div className={cn("rounded-lg border border-border p-2 text-muted-foreground", accent)}>
          <Icon className="size-4" />
        </div>
      </CardContent>
    </Card>
  )
}
