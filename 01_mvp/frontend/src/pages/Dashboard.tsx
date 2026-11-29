import type { Backtest, Cell, DateInfo, Meta } from "@/lib/api"
import { pct, risk } from "@/lib/risk"
import { AlertList } from "@/components/AlertList"
import { MetricCard } from "@/components/MetricCard"
import { RiskMap } from "@/components/RiskMap"
import { RiskBadge } from "@/components/RiskBadge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { ArrowRight, CalendarDays, Crosshair, Flame, Layers, Target, TrendingUp } from "lucide-react"

export function Dashboard({
  meta,
  backtest,
  dates,
  date,
  setDate,
  cells,
  alerts,
  selected,
  onSelect,
  onOpenQueue,
}: {
  meta: Meta
  backtest: Backtest | null
  dates: DateInfo[]
  date: string
  setDate: (value: string) => void
  cells: Cell[]
  alerts: Cell[]
  selected: Cell | null
  onSelect: (cell: Cell) => void
  onOpenQueue: () => void
}) {
  const t = backtest?.test
  const positives = dates.find((d) => d.date === date)?.positives ?? 0
  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Прогноз на день</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            {meta.region} · {meta.period} · уровни риска по рангу внутри дня
          </p>
        </div>
        <div className="flex items-center gap-2">
          <CalendarDays className="size-4 text-muted-foreground" />
          <Select value={date} onValueChange={setDate}>
            <SelectTrigger className="w-[190px]">
              <SelectValue placeholder="Дата" />
            </SelectTrigger>
            <SelectContent>
              {dates.map((d) => (
                <SelectItem key={d.date} value={d.date}>
                  {d.date} · {d.positives} пож.
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard
          label="PR-AUC"
          value={t ? t.pr_auc.toFixed(2).replace(".", ",") : "—"}
          note="случайное ранжирование 0,17"
          icon={Target}
        />
        <MetricCard
          label="Топ-30% площади"
          value={t ? pct(t.capture_area_top30) : "—"}
          note="на тесте 2025, case-control"
          icon={TrendingUp}
        />
        <MetricCard
          label="Spatial CV"
          value={backtest ? backtest.spatial_cv.mean_pr_auc.toFixed(2).replace(".", ",") : "—"}
          note="PR-AUC по блокам 100 км"
          icon={Crosshair}
        />
        <MetricCard label="Ячеек в выборке" value={cells.length.toLocaleString("ru-RU")} note={`${positives} пожаров в дате`} icon={Flame} />
        <MetricCard label="Модель" value={meta.model.replace("LightGBM ", "")} note={`${meta.features} признаков · ${meta.model_detail}`} icon={Layers} />
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]">
        <Card className="overflow-hidden">
          <CardHeader className="flex-row items-center justify-between gap-3 border-b border-border pb-3">
            <div>
              <CardTitle>Карта риска</CardTitle>
              <CardDescription>Клик по точке открывает карточку очага</CardDescription>
            </div>
            <div className="hidden items-center gap-3 text-[11px] text-muted-foreground sm:flex">
              {[1, 2, 3, 4, 5].map((level) => (
                <span key={level} className="inline-flex items-center gap-1">
                  <span className="size-2 rounded-full" style={{ backgroundColor: risk(level).color }} />
                  {level}
                </span>
              ))}
            </div>
          </CardHeader>
          <CardContent className="p-0">
            <RiskMap cells={cells} selected={selected} onSelect={onSelect} />
          </CardContent>
        </Card>

        <Card className="flex flex-col overflow-hidden">
          <CardHeader className="flex-row items-start justify-between gap-3 border-b border-border pb-3">
            <div>
              <CardTitle>Очередь очагов</CardTitle>
              <CardDescription>{alerts.length ? `Топ-${Math.min(alerts.length, 8)} по вероятности` : "Нет очагов"}</CardDescription>
            </div>
            <Button variant="ghost" size="sm" onClick={onOpenQueue}>
              Все <ArrowRight className="size-4" />
            </Button>
          </CardHeader>
          <CardContent className="p-0">
            <AlertList alerts={alerts.slice(0, 8)} selected={selected} onSelect={onSelect} compact />
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
        <Card>
          <CardHeader>
            <CardTitle>Что видит диспетчер</CardTitle>
            <CardDescription>Верхняя карточка — выбранный очаг; ниже — логика уровней</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {selected ? (
              <div className="flex flex-col gap-3 rounded-lg border border-border p-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <RiskBadge level={selected.risk_level} />
                    <span className="text-sm font-semibold">{(selected.prob * 100).toFixed(0)} из 100</span>
                  </div>
                  <div className="text-sm text-muted-foreground">{selected.explanation}</div>
                </div>
                <div className="text-sm font-medium">{selected.recommended_action}</div>
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground">
                Выберите точку на карте или очаг в очереди.
              </div>
            )}
            <Separator />
            <div className="grid gap-3 text-sm sm:grid-cols-2">
              {[
                ["1", "Низкий", "Обычный режим"],
                ["2", "Умеренный", "Фоновое наблюдение"],
                ["3", "Повышенный", "Плановый патруль"],
                ["4", "Высокий", "Усилить патруль"],
                ["5", "Критический", "Проверить очаг первым"],
              ].map(([level, label, action]) => (
                <div key={level} className="flex items-center justify-between gap-2 rounded-md border border-border px-3 py-2">
                  <span className="flex items-center gap-2">
                    <span className="size-2 rounded-full" style={{ backgroundColor: risk(Number(level)).color }} />
                    {level} · {label}
                  </span>
                  <span className="text-xs text-muted-foreground">{action}</span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Контекст дня</CardTitle>
            <CardDescription>Не только риск, но и данные</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Дата</span>
              <span className="font-medium">{date}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Ячеек</span>
              <span className="font-medium">{cells.length}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Пожаров</span>
              <span className="font-medium">{positives}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Макс. риск</span>
              <span className="font-medium">{cells.length ? Math.round(Math.max(...cells.map((c) => c.prob)) * 100) : "—"}</span>
            </div>
            <Separator />
            <p className="text-xs leading-relaxed text-muted-foreground">
              Уровни 1–5 — это ранг вероятности внутри дня. Для боевого режима пороги нужно калибровать под
              ёмкость службы и ценность территории.
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
