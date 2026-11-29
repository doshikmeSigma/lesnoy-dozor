import type { Cell } from "@/lib/api"
import { risk } from "@/lib/risk"
import { Badge } from "@/components/ui/badge"
import { ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"

export function AlertList({
  alerts,
  selected,
  onSelect,
  compact = false,
}: {
  alerts: Cell[]
  selected: Cell | null
  onSelect: (cell: Cell) => void
  compact?: boolean
}) {
  if (alerts.length === 0) {
    return <div className="p-6 text-sm text-muted-foreground">На эту дату нет очагов в выборке.</div>
  }
  return (
    <div className={cn("divide-y divide-border", compact ? "max-h-[520px] overflow-auto" : "")}>
      {alerts.map((cell, index) => {
        const r = risk(cell.risk_level)
        const isSelected = selected?.cell_x === cell.cell_x && selected?.cell_y === cell.cell_y
        return (
          <button
            key={`${cell.cell_x}-${cell.cell_y}`}
            type="button"
            onClick={() => onSelect(cell)}
            className={cn(
              "flex w-full items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-muted/50",
              isSelected && "bg-muted/70",
            )}
          >
            <div className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-full border border-border text-xs font-semibold tabular-nums">
              {index + 1}
            </div>
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="size-2 rounded-full" style={{ backgroundColor: r.color }} />
                  <span className="text-sm font-medium">Уровень {cell.risk_level}</span>
                  <Badge variant="subtle" className="hidden sm:inline-flex">
                    {cell.lesnichestvo ?? "—"}
                  </Badge>
                </div>
                <span className="text-sm font-semibold tabular-nums">{(cell.prob * 100).toFixed(0)} <span className="text-[10px] font-normal text-muted-foreground">из 100</span></span>
              </div>
              <div className="line-clamp-2 text-xs text-muted-foreground">{cell.explanation}</div>
              {!compact && (
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
                  <span>ИСДМ: {cell.isdm_cand_10km_7d} за 7 дн.</span>
                  <span>Без осадков: {cell.days_since_rain} дн.</span>
                  {cell.days_since_fire_5km < 9999 && <span>Пожар в 5 км: {cell.days_since_fire_5km} дн. назад</span>}
                  <span>VPD: {cell.vpd_kpa ?? "—"} кПа</span>
                </div>
              )}
            </div>
            <ChevronRight className="mt-1 size-4 shrink-0 text-muted-foreground" />
          </button>
        )
      })}
    </div>
  )
}
