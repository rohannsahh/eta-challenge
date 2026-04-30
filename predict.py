"""Submission interface — this is what Gobblecube's grader imports.

Approach 4: Stacked model — zone-pair lookup + LightGBM residual.
  prediction = zone_pair_avg(pickup, dropoff) + lgbm_residual(all features)
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_MODEL = _BUNDLE["model"]
_PAIR_STATS: dict = _BUNDLE["pair_stats"]
_GLOBAL_MEAN: float = _BUNDLE["global_mean"]
_PICKUP_AVG: dict = _BUNDLE["pickup_avg"]
_DROPOFF_AVG: dict = _BUNDLE["dropoff_avg"]
_HAVERSINE: dict = _BUNDLE["haversine_lookup"]
_DEFAULT_HAV: float = _BUNDLE["default_haversine"]
_CENTROIDS: dict = _BUNDLE["centroids"]

_DEFAULT_COORD = (40.7128, -74.0060)  # NYC center fallback
_NYC_HOLIDAYS = {
    (1, 1), (1, 16), (2, 20), (5, 29), (6, 19),
    (7, 4), (9, 4), (10, 9), (11, 10), (11, 23), (12, 25),
}
_DEFAULT_STATS = {
    "mean": _GLOBAL_MEAN, "median": _GLOBAL_MEAN,
    "count": 0, "p25": _GLOBAL_MEAN, "p75": _GLOBAL_MEAN,
}


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,   # NYC taxi zone, 1-265
            "dropoff_zone":    int,
            "requested_at":    str,   # ISO 8601 datetime
            "passenger_count": int,
        }
    """
    ts = datetime.fromisoformat(request["requested_at"])
    pu = int(request["pickup_zone"])
    do = int(request["dropoff_zone"])
    hour = ts.hour
    dow = ts.weekday()
    month = ts.month

    is_rush_hour = int((7 <= hour <= 9 and dow < 5) or (16 <= hour <= 19 and dow < 5))
    is_weekend = int(dow >= 5)
    is_night = int(hour >= 22 or hour <= 5)
    is_holiday = int((month, ts.day) in _NYC_HOLIDAYS)
    hour_x_dow = hour * 7 + dow

    stats = _PAIR_STATS.get((pu, do), _DEFAULT_STATS)
    pu_coord = _CENTROIDS.get(pu, _DEFAULT_COORD)
    do_coord = _CENTROIDS.get(do, _DEFAULT_COORD)

    import pandas as pd
    x = pd.DataFrame([{
        "pickup_zone":      float(pu),
        "dropoff_zone":     float(do),
        "hour":             float(hour),
        "dow":              float(dow),
        "month":            float(month),
        "passenger_count":  float(request["passenger_count"]),
        "is_rush_hour":     float(is_rush_hour),
        "is_weekend":       float(is_weekend),
        "is_night":         float(is_night),
        "is_holiday":       float(is_holiday),
        "hour_x_dow":       float(hour_x_dow),
        "zone_pair_avg":    float(stats["mean"]),
        "zone_pair_median": float(stats["median"]),
        "zone_pair_count":  float(stats["count"]),
        "zone_pair_p25":    float(stats["p25"]),
        "zone_pair_p75":    float(stats["p75"]),
        "pickup_zone_avg":  float(_PICKUP_AVG.get(pu, _GLOBAL_MEAN)),
        "dropoff_zone_avg": float(_DROPOFF_AVG.get(do, _GLOBAL_MEAN)),
        "haversine_km":     float(_HAVERSINE.get((pu, do), _DEFAULT_HAV)),
        "pickup_lat":       float(pu_coord[0]),
        "pickup_lon":       float(pu_coord[1]),
        "dropoff_lat":      float(do_coord[0]),
        "dropoff_lon":      float(do_coord[1]),
    }])
    base = stats["mean"]
    residual = float(_MODEL.predict(x)[0])
    return float(base + residual)
