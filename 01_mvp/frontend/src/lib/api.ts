export type Cell = {
  cell_x: number
  cell_y: number
  lat: number
  lon: number
  prob: number
  prob_cal: number | null
  risk_level: number
  label: number
  label_text: string
  area_sum: number
  is_large: number
  lesnichestvo: string
  aviation_zone: string
  n_fire_7d: number
  n_fire_14d: number
  isdm_cand_10km_7d: number
  days_since_rain: number
  days_since_fire_5km: number
  fire_prev_dist_30d: number | null
  vpd_kpa: number | null
  wind_ms: number | null
  temperature_2m_mean: number | null
  precip_7d: number | null
  nesterov: number | null
  kpo_class: number
  region_fire_7d: number
  region_fire_7d_ratio: number | null
  n_fire_pre2021_10km: number
  dist_large_fire_pre2021: number | null
  settlement_dist_mean_10km_pre2021: number | null
  cum_precip_anom: number | null
  explanation: string
  recommended_action: string
}

export type DateInfo = {
  date: string
  rows: number
  positives: number
  max_prob: number
}

export type Metrics = {
  n: number
  pos: number
  roc_auc: number
  pr_auc: number
  brier: number
  pr_auc_random: number
  capture_pos_top10: number
  capture_pos_top30: number
  capture_area_top10: number
  capture_area_top30: number
}

export type Backtest = {
  test: Metrics
  val: Metrics
  gains: { label: string; pos: number; area: number }[]
  models: { name: string; target: string; roc: number; pr: number; top30: string }[]
  importance: { feature: string; gain: number }[]
  calibration: {
    brier_raw: number
    brier_isotonic: number
    ece_raw: number
    ece_isotonic: number
    note: string
  }
  spatial_cv: {
    folds: { fold: number; n: number; pos: number; pr_auc: number; roc_auc: number }[]
    mean_pr_auc: number
    mean_roc_auc: number
    note: string
  }
}

export type DatasetInfo = {
  region: string
  period: string
  rows: number
  positives: number
  negatives: number
  features: number
  split: { train: string; val: string; test: string }
  sources: { name: string; role: string; rows?: number; points?: number; count?: string }[]
  excluded: string[]
  limitations: string[]
}

export type Meta = {
  product: string
  subtitle: string
  region: string
  period: string
  default_date: string
  rows: number
  dates: number
  model: string
  model_detail: string
  features: number
  spatial_cv_pr: number
  calibration_ece: number
  dataset: DatasetInfo
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`API ${response.status}`)
  return response.json() as Promise<T>
}

export const api = {
  meta: () => getJson<Meta>("/api/meta"),
  dates: () => getJson<{ dates: DateInfo[] }>("/api/dates"),
  risk: (date: string) => getJson<{ date: string; count: number; cells: Cell[] }>(`/api/risk?date=${date}`),
  alerts: (date: string, limit = 20) =>
    getJson<{ date: string; alerts: Cell[] }>(`/api/alerts?date=${date}&limit=${limit}`),
  backtest: () => getJson<Backtest>("/api/backtest"),
}
