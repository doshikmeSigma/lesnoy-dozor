import type { Cell, DateInfo } from "@/lib/api"
import { AlertList } from "@/components/AlertList"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"

export function Queue({
  alerts,
  selected,
  onSelect,
  date,
  dates,
}: {
  alerts: Cell[]
  selected: Cell | null
  onSelect: (cell: Cell) => void
  date: string
  dates: DateInfo[]
}) {
  const day = dates.find((d) => d.date === date)
  const large = alerts.filter((a) => a.is_large === 1).length
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Очередь очагов</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Приоритизация по вероятности; для боевого режима добавьте ожидаемую площадь и ценность территории.
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        <Badge variant="outline">{date}</Badge>
        <Badge variant="subtle">{alerts.length} очагов</Badge>
        <Badge variant="subtle">{day?.positives ?? 0} пожаров в дате</Badge>
        {large > 0 && <Badge variant="outline">{large} крупных</Badge>}
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Список приоритетов</CardTitle>
          <CardDescription>Нажмите на строку, чтобы открыть карточку и объяснение</CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <AlertList alerts={alerts} selected={selected} onSelect={onSelect} />
        </CardContent>
      </Card>
    </div>
  )
}
