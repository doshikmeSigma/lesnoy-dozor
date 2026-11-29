import type { Cell } from "@/lib/api"
import { RiskBadge } from "@/components/RiskBadge"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { Sheet, SheetContent, SheetDescription, SheetFooter, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Activity, Download, Droplets, Flame, MapPin, Radar, Thermometer, Wind } from "lucide-react"

function download(cell: Cell) {
  const blob = new Blob([JSON.stringify(cell, null, 2)], { type: "application/json" })
  const url = URL.createObjectURL(blob)
  const a = document.createElement("a")
  a.href = url
  a.download = `alert_${cell.cell_x}_${cell.cell_y}.json`
  a.click()
  URL.revokeObjectURL(url)
}

export function DetailSheet({
  cell,
  open,
  onOpenChange,
}: {
  cell: Cell | null
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  if (!cell) return null
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="overflow-y-auto">
        <SheetHeader>
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <MapPin className="size-3.5" />
            {cell.lesnichestvo ?? "Иркутская область"} · {cell.aviation_zone ?? "—"}
          </div>
          <SheetTitle className="text-2xl">{(cell.prob * 100).toFixed(0)} · относительный риск</SheetTitle>
          <SheetDescription>{cell.explanation}</SheetDescription>
        </SheetHeader>

        <div className="space-y-5 px-5">
          <div className="flex flex-wrap items-center gap-2">
            <RiskBadge level={cell.risk_level} />
            {cell.label === 1 && <span className="text-xs text-muted-foreground">Факт: пожар</span>}
            {cell.is_large === 1 && <span className="text-xs font-medium">Крупный очаг</span>}
          </div>

          <div className="rounded-lg border border-border bg-muted/40 p-4">
            <div className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Рекомендация</div>
            <div className="mt-1 text-sm font-medium">{cell.recommended_action}</div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Flame className="size-3.5" /> Пожары рядом
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.n_fire_7d}</div>
              <div className="text-[11px] text-muted-foreground">за 7 дней</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Flame className="size-3.5" /> ИСДМ
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.isdm_cand_10km_7d}</div>
              <div className="text-[11px] text-muted-foreground">аномалий за 7 дней</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Droplets className="size-3.5" /> Без осадков
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.days_since_rain}</div>
              <div className="text-[11px] text-muted-foreground">дней</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Thermometer className="size-3.5" /> Температура
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.temperature_2m_mean ?? "—"}°</div>
              <div className="text-[11px] text-muted-foreground">средняя за день</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Wind className="size-3.5" /> Ветер
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.wind_ms ?? "—"}</div>
              <div className="text-[11px] text-muted-foreground">м/с</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Droplets className="size-3.5" /> Осадки
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.precip_7d ?? "—"}</div>
              <div className="text-[11px] text-muted-foreground">мм за 7 дней</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Flame className="size-3.5" /> Пожар в 5 км
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.days_since_fire_5km >= 9999 ? "—" : cell.days_since_fire_5km}</div>
              <div className="text-[11px] text-muted-foreground">дней назад</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Radar className="size-3.5" /> Очаг за 30 дней
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.fire_prev_dist_30d === null || cell.fire_prev_dist_30d >= 99 ? "—" : cell.fire_prev_dist_30d}</div>
              <div className="text-[11px] text-muted-foreground">км до ближайшего</div>
            </div>
            <div className="rounded-lg border border-border p-3">
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Activity className="size-3.5" /> Регион за 7 дней
              </div>
              <div className="mt-1 text-lg font-semibold">{cell.region_fire_7d}</div>
              <div className="text-[11px] text-muted-foreground">пожаров, x{cell.region_fire_7d_ratio ?? "—"} к норме</div>
            </div>
          </div>

          <Separator />
          <div className="text-xs leading-relaxed text-muted-foreground">
            Относительный риск — балл v4-ансамбля на case-control выборке 1:5. Калибровка isotonic на 2024
            снижает ECE до 0,014, но вероятности относятся к выборке, а не к реальной распространённости.
            Уровни 1–5 построены по рангу внутри дня.
          </div>
        </div>

        <SheetFooter>
          <Button variant="outline" onClick={() => download(cell)}>
            <Download className="size-4" /> Экспорт JSON
          </Button>
          <Button onClick={() => onOpenChange(false)}>Закрыть</Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  )
}
