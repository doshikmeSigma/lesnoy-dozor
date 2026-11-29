import type { Backtest } from "@/lib/api"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Badge } from "@/components/ui/badge"
import { MetricCard } from "@/components/MetricCard"
import { BarChart3, Target, TrendingUp, Trophy } from "lucide-react"
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

export function BacktestPage({ backtest }: { backtest: Backtest }) {
  const t = backtest.test
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Бэктест</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Обучение 2021–2023, валидация 2024, тест 2025. Метрики на case-control выборке 1:5.
        </p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="ROC-AUC" value={t.roc_auc.toFixed(2).replace(".", ",")} note="тест 2025" icon={BarChart3} />
        <MetricCard label="PR-AUC" value={t.pr_auc.toFixed(2).replace(".", ",")} note={`случайное ${t.pr_auc_random.toFixed(2).replace(".", ",")}`} icon={Target} />
        <MetricCard label="Топ-30% площади" value={`${Math.round(t.capture_area_top30 * 100)}%`} note="case-control" icon={TrendingUp} />
        <MetricCard label="Топ-30% очагов" value={`${Math.round(t.capture_pos_top30 * 100)}%`} note="полнота" icon={Trophy} />
      </div>

      <Card>
        <CardHeader className="flex-row items-start justify-between gap-3">
          <div>
            <CardTitle>Проверка честности</CardTitle>
            <CardDescription>Не только случайный time-split: пространственные блоки и калибровка</CardDescription>
          </div>
          <Badge variant="subtle">v4 ensemble</Badge>
        </CardHeader>
        <CardContent className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {[
            ["Spatial CV PR-AUC", backtest.spatial_cv.mean_pr_auc.toFixed(2).replace(".", ","), "блоки 100×100 км"],
            ["Spatial CV ROC-AUC", backtest.spatial_cv.mean_roc_auc.toFixed(2).replace(".", ","), "блоки 100×100 км"],
            ["ECE до калибровки", backtest.calibration.ece_raw.toFixed(2).replace(".", ","), "надёжность вероятностей"],
            ["ECE после isotonic", backtest.calibration.ece_isotonic.toFixed(2).replace(".", ","), "fit на 2024, тест 2025"],
          ].map(([label, value, note]) => (
            <div key={label} className="rounded-lg border border-border p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{label}</div>
              <div className="mt-1 text-xl font-semibold tabular-nums">{value}</div>
              <div className="text-[11px] text-muted-foreground">{note}</div>
            </div>
          ))}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Кумулятивный захват</CardTitle>
          <CardDescription>Доля положительных и площади в топ-X% строк по вероятности</CardDescription>
        </CardHeader>
        <CardContent className="h-[320px] pt-2">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={backtest.gains} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#737373" }} />
              <YAxis unit="%" tick={{ fontSize: 11, fill: "#737373" }} />
              <Tooltip
                formatter={(value: unknown) => `${value}%`}
                contentStyle={{ borderRadius: 8, border: "1px solid #e5e5e5", fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line type="monotone" dataKey="pos" name="Положительные" stroke="#0a0a0a" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="area" name="Площадь" stroke="#737373" strokeWidth={2} strokeDasharray="4 4" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </CardContent>
      </Card>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle>Сравнение моделей</CardTitle>
            <CardDescription>Одна метрика не описывает продукт: смотрите на цель и топ-30%</CardDescription>
          </CardHeader>
          <CardContent className="p-0">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Модель</TableHead>
                  <TableHead>Target</TableHead>
                  <TableHead className="text-right">ROC</TableHead>
                  <TableHead className="text-right">PR-AUC</TableHead>
                  <TableHead>Топ-30%</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {backtest.models.map((m) => (
                  <TableRow key={m.name}>
                    <TableCell className="font-medium">{m.name}</TableCell>
                    <TableCell className="text-muted-foreground">{m.target}</TableCell>
                    <TableCell className="text-right tabular-nums">{m.roc.toFixed(3).replace(".", ",")}</TableCell>
                    <TableCell className="text-right tabular-nums">{m.pr.toFixed(3).replace(".", ",")}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{m.top30}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between">
            <div>
              <CardTitle>Важность признаков</CardTitle>
              <CardDescription>Топ-12 по gain</CardDescription>
            </div>
            <Badge variant="subtle">v4 ensemble</Badge>
          </CardHeader>
          <CardContent className="space-y-2">
            {backtest.importance.map((f) => {
              const max = backtest.importance[0]?.gain || 1
              return (
                <div key={f.feature} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="truncate font-mono">{f.feature}</span>
                    <span className="tabular-nums text-muted-foreground">{Math.round(f.gain).toLocaleString("ru-RU")}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                    <div className="h-full rounded-full bg-foreground" style={{ width: `${(f.gain / max) * 100}%` }} />
                  </div>
                </div>
              )
            })}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
