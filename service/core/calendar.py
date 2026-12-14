import datetime as dt
import numpy as np

CAL_FEATURES = ["doy_sin", "doy_cos", "is_weekend", "is_holiday", "is_pre_holiday", "is_winter"]
HOLIDAYS = {(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
            (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)}


def _doy(d):
    x = np.datetime64(str(d), "D")
    return int((x - x.astype("datetime64[Y]")).astype(int)) + 1


def cal_features(d):
    x = np.datetime64(str(d), "D")
    py = x.astype(object)
    m, day = py.month, py.day
    ang = 2 * np.pi * (_doy(d) - 1) / 366.0
    nxt = py + dt.timedelta(days=1)
    return {"doy_sin": float(np.sin(ang)), "doy_cos": float(np.cos(ang)),
            "is_weekend": float(py.weekday() >= 5),
            "is_holiday": float((m, day) in HOLIDAYS),
            "is_pre_holiday": float((nxt.month, nxt.day) in HOLIDAYS),
            "is_winter": float(m in (11, 12, 1, 2, 3))}