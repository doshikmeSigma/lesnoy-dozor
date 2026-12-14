import argparse
import pandas as pd
from core.config import TRAINING_DATA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=24, choices=[24, 48, 72])
    a = ap.parse_args()
    df = pd.read_csv(TRAINING_DATA / "fire_points_irkutsk_2016_2025.csv", parse_dates=["det_date"])
    df = df.dropna(subset=["lat", "lon", "det_date"])
    df = df[(df.lat.between(50, 65)) & (df.lon.between(95, 120))].copy()
    df["date"] = df.det_date.dt.normalize()
    df["month"] = df.det_date.dt.month
    df["year"] = df.det_date.dt.year
    summer = df[df.month.between(5, 9)]
    pool = summer[summer.year == a.year] if a.year else summer
    if pool.empty:
        pool = summer
    g = pool.groupby("date").agg(n=("lat", "size"), lat=("lat", "mean"), lon=("lon", "mean")).reset_index()
    g = g.sort_values("n", ascending=False)
    days = a.horizon // 24
    print("Топ дат по числу пожаров (май-сентябрь):")
    for _, r in g.head(8).iterrows():
        base = r["date"] - pd.Timedelta(days=days)
        print(f"  {r['date'].date()}  пожаров={int(r['n'])}  центр=({r['lat']:.2f},{r['lon']:.2f})  база={base.date()}  горизонт={a.horizon}")
    best = g.iloc[0]
    base = best["date"] - pd.Timedelta(days=days)
    print()
    print("РЕКОМЕНДАЦИЯ ДЛЯ ПОКАЗА:")
    print(f"  Режим проверки ВКЛ, дата базы = {base.date()}, горизонт = {a.horizon} ч")
    print(f"  Окно ({base.date()}, {best['date'].date()}] содержит {int(best['n'])} пожаров, центр ({best['lat']:.2f}, {best['lon']:.2f})")
    print("  Районы: все или содержащие центр, разрешение 500 м - 1 км")

if __name__ == "__main__":
    main()