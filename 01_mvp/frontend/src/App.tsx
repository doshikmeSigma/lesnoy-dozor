import { useCallback, useEffect, useRef, useState } from "react"
import { api, type Backtest, type Cell, type DateInfo, type Meta } from "@/lib/api"
import { cn } from "@/lib/utils"
import { Dashboard } from "@/pages/Dashboard"
import { Queue } from "@/pages/Queue"
import { BacktestPage } from "@/pages/Backtest"
import { Methodology } from "@/pages/Methodology"
import { DetailSheet } from "@/components/DetailSheet"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Flame, RefreshCw } from "lucide-react"

type Tab = "dashboard" | "queue" | "backtest" | "method"

const TABS: Tab[] = ["dashboard", "queue", "backtest", "method"]

export default function App() {
  const requested = new URLSearchParams(window.location.search).get("tab") as Tab | null
  const [tab, setTab] = useState<Tab>(requested && TABS.includes(requested) ? requested : "dashboard")
  const [meta, setMeta] = useState<Meta | null>(null)
  const [dates, setDates] = useState<DateInfo[]>([])
  const [backtest, setBacktest] = useState<Backtest | null>(null)
  const [date, setDate] = useState("")
  const [cells, setCells] = useState<Cell[]>([])
  const [alerts, setAlerts] = useState<Cell[]>([])
  const [selected, setSelected] = useState<Cell | null>(null)
  const [sheetOpen, setSheetOpen] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [refresh, setRefresh] = useState(0)
  const opened = useRef(false)

  useEffect(() => {
    let alive = true
    setLoading(true)
    Promise.all([api.meta(), api.dates(), api.backtest()])
      .then(([m, d, b]) => {
        if (!alive) return
        setMeta(m)
        setDates(d.dates)
        setBacktest(b)
        setDate((current) => current || m.default_date)
        setError(null)
      })
      .catch((e: Error) => alive && setError(e.message))
      .finally(() => alive && setLoading(false))
    return () => {
      alive = false
    }
  }, [refresh])

  useEffect(() => {
    if (!date) return
    let alive = true
    setLoading(true)
    Promise.all([api.risk(date), api.alerts(date, 50)])
      .then(([r, a]) => {
        if (!alive) return
        setCells(r.cells)
        setAlerts(a.alerts)
        setSelected(null)
        setError(null)
        if (!opened.current && new URLSearchParams(window.location.search).get("open") === "1" && a.alerts.length > 0) {
          opened.current = true
          setSelected(a.alerts[0])
          setSheetOpen(true)
        }
      })
      .catch((e: Error) => alive && setError(e.message))
      .finally(() => alive && setLoading(false))
    return () => {
      alive = false
    }
  }, [date, refresh])

  const openCell = useCallback((cell: Cell) => {
    setSelected(cell)
    setSheetOpen(true)
  }, [])

  if (error && !meta) {
    return (
      <div className="mx-auto flex min-h-screen max-w-xl items-center p-6">
        <Alert variant="destructive">
          <AlertTitle>API недоступен</AlertTitle>
          <AlertDescription>
            Запустите backend на 127.0.0.1:8000. Ошибка: {error}
          </AlertDescription>
        </Alert>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-background">
      <header className="sticky top-0 z-40 border-b border-border bg-background/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-3 lg:flex-row lg:items-center lg:justify-between lg:px-6">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex size-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
                <Flame className="size-4" />
              </div>
              <div>
                <div className="text-sm font-semibold leading-none tracking-tight">Лесной дозор</div>
                <div className="mt-1 text-[11px] text-muted-foreground">
                  {meta?.region ?? "Иркутская область"} · MVP
                </div>
              </div>
            </div>
            <div className="flex items-center gap-2 lg:hidden">
              <Badge variant="outline">{meta?.model ?? "LightGBM"}</Badge>
              <Button size="icon" variant="ghost" onClick={() => setRefresh((x) => x + 1)} aria-label="Обновить">
                <RefreshCw className={cn("size-4", loading && "animate-spin")} />
              </Button>
            </div>
          </div>

          <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)} className="w-full lg:w-auto">
            <TabsList className="grid w-full grid-cols-4 lg:w-auto">
              <TabsTrigger value="dashboard">Обзор</TabsTrigger>
              <TabsTrigger value="queue">Очередь</TabsTrigger>
              <TabsTrigger value="backtest">Бэктест</TabsTrigger>
              <TabsTrigger value="method">Методика</TabsTrigger>
            </TabsList>
          </Tabs>

          <div className="hidden items-center gap-2 lg:flex">
            <Badge variant="subtle">{meta?.model ?? "LightGBM"}</Badge>
            <Button size="sm" variant="outline" onClick={() => setRefresh((x) => x + 1)}>
              <RefreshCw className={cn("size-4", loading && "animate-spin")} />
              Обновить
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-4 py-6 lg:px-6">
        {error && meta && (
          <Alert variant="destructive" className="mb-4">
            <AlertTitle>Ошибка загрузки</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {!meta || !backtest ? (
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {Array.from({ length: 4 }).map((_, i) => (
              <Skeleton key={i} className="h-28 rounded-xl" />
            ))}
            <Skeleton className="h-[520px] rounded-xl sm:col-span-2 xl:col-span-3" />
            <Skeleton className="h-[520px] rounded-xl" />
          </div>
        ) : (
          <>
            <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)}>
              <TabsContent value="dashboard">
                <Dashboard
                  meta={meta}
                  backtest={backtest}
                  dates={dates}
                  date={date}
                  setDate={setDate}
                  cells={cells}
                  alerts={alerts}
                  selected={selected}
                  onSelect={openCell}
                  onOpenQueue={() => setTab("queue")}
                />
              </TabsContent>
              <TabsContent value="queue">
                <Queue alerts={alerts} selected={selected} onSelect={openCell} date={date} dates={dates} />
              </TabsContent>
              <TabsContent value="backtest">
                <BacktestPage backtest={backtest} />
              </TabsContent>
              <TabsContent value="method">
                <Methodology meta={meta} />
              </TabsContent>
            </Tabs>
          </>
        )}
      </main>

      <footer className="border-t border-border px-4 py-6 text-xs text-muted-foreground lg:px-6">
        <div className="mx-auto flex max-w-[1440px] flex-col justify-between gap-2 sm:flex-row">
          <span>MVP · FastAPI + React + shadcn/ui · локальный запуск</span>
          <span>Данные: 1-ЛО, ИСДМ-Рослесхоз, Open-Meteo. Учебный прототип, не оперативный прогноз.</span>
        </div>
      </footer>

      <DetailSheet cell={selected} open={sheetOpen} onOpenChange={setSheetOpen} />
    </div>
  )
}
