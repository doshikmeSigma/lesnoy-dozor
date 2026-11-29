import json, urllib.request, urllib.parse, time, os
from pathlib import Path
import pandas as pd

points = [(lat, lon) for lat in [52,55,58,61] for lon in [100,106,112]]
rows=[]
for lat, lon in points:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": "2021-01-01", "end_date": "2025-12-31",
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_mean,wind_direction_10m_dominant,precipitation_sum,soil_moisture_0_to_7cm_mean",
        "timezone": "Asia/Irkutsk",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    print("fetch", lat, lon)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data=json.load(r)
            break
        except Exception as e:
            print("retry", e); time.sleep(5)
    else:
        print("FAILED", lat, lon); continue
    d=data["daily"]
    df=pd.DataFrame(d)
    df["point_lat"]=lat; df["point_lon"]=lon
    df["elevation"]=data.get("elevation")
    rows.append(df)
    time.sleep(1.5)
out=pd.concat(rows,ignore_index=True)
out["time"]=pd.to_datetime(out["time"])
BASE=str(Path(__file__).resolve().parent)
out.to_csv(BASE+"/data/weather_irkutsk_daily.csv",index=False)
print(out.shape, out.time.min(), out.time.max())
print(out.head().to_string())
