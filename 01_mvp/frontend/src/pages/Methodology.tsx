import type { Meta } from "@/lib/api"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { Database, FlaskConical, ShieldAlert, Workflow } from "lucide-react"

export function Methodology({ meta }: { meta: Meta }) {
  const d = meta.dataset
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Методика</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Как собран датасет, что обучалось и где границы применимости.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader className="flex-row items-center gap-2">
            <Database className="size-4" />
            <div>
              <CardTitle>Данные</CardTitle>
              <CardDescription>{d.region} · {d.period}</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center justify-between"><span className="text-muted-foreground">Строк</span><span className="font-medium">{d.rows.toLocaleString("ru-RU")}</span></div>
            <div className="flex items-center justify-between"><span className="text-muted-foreground">Положительных</span><span className="font-medium">{d.positives.toLocaleString("ru-RU")}</span></div>
            <div className="flex items-center justify-between"><span className="text-muted-foreground">Отрицательных</span><span className="font-medium">{d.negatives.toLocaleString("ru-RU")}</span></div>
            <div className="flex items-center justify-between"><span className="text-muted-foreground">Признаков</span><span className="font-medium">{d.features}</span></div>
            <Separator />
            <div className="flex flex-wrap gap-2">
              <Badge variant="outline">train {d.split.train}</Badge>
              <Badge variant="outline">val {d.split.val}</Badge>
              <Badge variant="outline">test {d.split.test}</Badge>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center gap-2">
            <FlaskConical className="size-4" />
            <div>
              <CardTitle>Источники</CardTitle>
              <CardDescription>Что взято и зачем</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {d.sources.map((s) => (
              <div key={s.name} className="space-y-0.5">
                <div className="flex items-center justify-between gap-2 text-sm">
                  <span className="font-medium">{s.name}</span>
                  <span className="text-xs text-muted-foreground">
                    {s.rows ? `${s.rows.toLocaleString("ru-RU")} строк` : s.points ? `${s.points} точек` : s.count}
                  </span>
                </div>
                <div className="text-xs text-muted-foreground">{s.role}</div>
              </div>
            ))}
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader className="flex-row items-center gap-2">
            <ShieldAlert className="size-4" />
            <div>
              <CardTitle>Что выкинули</CardTitle>
              <CardDescription>Чтобы не было утечек и ложной точности</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2 text-sm text-muted-foreground">
              {d.excluded.map((x) => (
                <li key={x} className="flex gap-2"><span className="text-foreground">—</span>{x}</li>
              ))}
            </ul>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center gap-2">
            <Workflow className="size-4" />
            <div>
              <CardTitle>Ограничения</CardTitle>
              <CardDescription>Что честно сказать жюри</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2 text-sm text-muted-foreground">
              {d.limitations.map((x) => (
                <li key={x} className="flex gap-2"><span className="text-foreground">—</span>{x}</li>
              ))}
            </ul>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Как это обновлять</CardTitle>
          <CardDescription>Ежедневный контур, а не одноразовый ноутбук</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3 text-sm sm:grid-cols-3">
          {[
            ["06:00", "Забрать прогноз погоды и новые данные ИСДМ"],
            ["06:10", "Посчитать признаки и прогнать router моделей"],
            ["06:15", "Опубликовать карту, очередь и run log"],
          ].map(([time, text]) => (
            <div key={time} className="rounded-lg border border-border p-4">
              <div className="text-xs font-medium text-muted-foreground">{time}</div>
              <div className="mt-1">{text}</div>
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  )
}
