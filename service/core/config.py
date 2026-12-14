import os
from pathlib import Path
from core.calendar import CAL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
TRAINING_DATA = Path(os.getenv("LD_TRAINING_DATA", ROOT / "seed"))

DATA = Path(os.getenv("LD_DATA_DIR", ROOT / "data"))
GEO = DATA / "geo"
LAYERS = GEO / "layers"
RASTERS = DATA / "rasters"
FIRES = DATA / "fires"
CLIMATE = DATA / "climate"
WEATHER = DATA / "weather"
RISK = DATA / "risk"
STORAGE = Path(os.getenv("LD_STORAGE_DIR", ROOT / "storage"))
ARTIFACTS = Path(os.getenv("LD_ARTIFACTS_DIR", ROOT / "ml" / "artifacts"))
DB_PATH = DATA / "service.db"

SECRET_KEY = os.getenv("LD_SECRET", "change-me-please")
REGION_NAME = "Иркутская область"

RES_RISK = float(os.getenv("LD_RES_RISK", "0.0009"))
RES_RELIEF = 0.0027
RES_DAILY = float(os.getenv("LD_RES_DAILY", "0.05"))
CUBE_STEP = float(os.getenv("LD_CUBE_STEP", "0.5"))
CUBE_START = os.getenv("LD_CUBE_START", "2015-01-01")
LOCAL_CRS = "+proj=aea +lat_1=52 +lat_2=64 +lat_0=58 +lon_0=105 +datum=WGS84 +units=m"

FORECAST_URLS = {
    24: os.getenv("LD_FORECAST_24", "http://127.0.0.1:8001"),
    48: os.getenv("LD_FORECAST_48", "http://127.0.0.1:8002"),
    72: os.getenv("LD_FORECAST_72", "http://127.0.0.1:8003"),
}
YANDEX_KEY = os.getenv("YANDEX_WEATHER_KEY", "")
GISMETEO_KEY = os.getenv("GISMETEO_KEY", "")

RISK_LOW = float(os.getenv("LD_RISK_LOW", "0.25"))
RISK_HIGH = float(os.getenv("LD_RISK_HIGH", "0.5"))

FEATURES = ["month", "zone", "dist_settl", "pop_near", "dist_road", "dist_water",
            "dist_forest", "dist_power", "dist_rail", "elev", "slope", "aspect",
            "dry_days", "p7", "p14", "p21", "p28", "t7", "t14", "t30", "hot_days",
            "wind_max", "wind_mean", "wind_min",
            "t7_anom", "t30_anom", "p28_anom", "dry_days_anom",
            "prev_fire_dist_km", "fire_n10km_30d", "fire_n10km_365d", "days_since_fire_10km",
            "isdm_prev_dist_km", "isdm_dist_7d", "isdm_n10km_7d", "isdm_n10km_30d",
            "fire_n5km_30d", "fire_n5km_365d", "fire_n20km_30d", "fire_n20km_365d",
            "isdm_n5km_7d", "isdm_n5km_30d", "isdm_n20km_7d", "isdm_n20km_30d",
            "lc_forest_frac_1km", "lc_grass_frac_1km", "lc_wetland_frac_1km",
            "lc_forest_frac_3km", "lc_grass_frac_3km", "lc_wetland_frac_3km",
            "lc_forest_frac_5km", "lc_grass_frac_5km", "lc_wetland_frac_5km"] + CAL_FEATURES
CAL_KEYS = CAL_FEATURES
AGG_KEYS = ["dry_days", "p7", "p14", "p21", "p28", "t7", "t14", "t30", "hot_days",
            "wind_max", "wind_mean", "wind_min",
            "t7_anom", "t30_anom", "p28_anom", "dry_days_anom"]
CUBE_VARS = ["tmean", "tmax", "precip", "wind_max", "wind_mean"]


def ensure_dirs():
    for p in (DATA, GEO, LAYERS, RASTERS, FIRES, CLIMATE, WEATHER, RISK, STORAGE, ARTIFACTS):
        p.mkdir(parents=True, exist_ok=True)