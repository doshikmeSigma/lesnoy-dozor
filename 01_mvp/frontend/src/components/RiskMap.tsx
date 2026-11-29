import { useEffect } from "react"
import { CircleMarker, MapContainer, TileLayer, Tooltip, useMap } from "react-leaflet"
import { latLngBounds } from "leaflet"
import type { Cell } from "@/lib/api"
import { risk } from "@/lib/risk"

function FitBounds({ cells }: { cells: Cell[] }) {
  const map = useMap()
  useEffect(() => {
    if (cells.length > 0) {
      map.fitBounds(latLngBounds(cells.map((c) => [c.lat, c.lon] as [number, number])), { padding: [28, 28] })
    }
  }, [cells, map])
  return null
}

export function RiskMap({
  cells,
  selected,
  onSelect,
}: {
  cells: Cell[]
  selected: Cell | null
  onSelect: (cell: Cell) => void
}) {
  return (
    <MapContainer
      center={[55.6, 104.4]}
      zoom={5}
      minZoom={4}
      maxZoom={12}
      scrollWheelZoom
      preferCanvas
      className="h-[520px] w-full"
    >
      <TileLayer
        url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
      />
      <FitBounds cells={cells} />
      {cells.map((cell) => {
        const r = risk(cell.risk_level)
        const isSelected = selected?.cell_x === cell.cell_x && selected?.cell_y === cell.cell_y
        return (
          <CircleMarker
            key={`${cell.cell_x}-${cell.cell_y}`}
            center={[cell.lat, cell.lon]}
            radius={isSelected ? 10 : 7}
            pathOptions={{
              color: isSelected ? "#0a0a0a" : "#ffffff",
              weight: isSelected ? 2 : 0.6,
              fillColor: r.color,
              fillOpacity: isSelected ? 1 : 0.82,
            }}
            eventHandlers={{ click: () => onSelect(cell) }}
          >
            <Tooltip direction="top" offset={[0, -6]} opacity={0.95}>
              <div className="space-y-0.5 text-[11px] leading-tight">
                <div className="font-semibold">Риск {(cell.prob * 100).toFixed(0)}</div>
                <div>
                  Уровень {cell.risk_level} · {r.label}
                </div>
                {cell.lesnichestvo && <div>{cell.lesnichestvo}</div>}
              </div>
            </Tooltip>
          </CircleMarker>
        )
      })}
    </MapContainer>
  )
}
