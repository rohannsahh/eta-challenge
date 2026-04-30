"""Submission interface — this is what Gobblecube's grader imports.

Approach 2: XGBoost with rich features.
All lookup tables (zone-pair averages, haversine distances) are bundled
into model.pkl so no external files are needed at inference.
"""

from __future__ import annotations

import math
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_MODEL = _BUNDLE["model"]
_PAIR_AVG: dict = _BUNDLE["pair_avg"]
_GLOBAL_MEAN: float = _BUNDLE["global_mean"]
_PICKUP_AVG: dict = _BUNDLE["pickup_avg"]
_DROPOFF_AVG: dict = _BUNDLE["dropoff_avg"]
_HAVERSINE: dict = _BUNDLE["haversine_lookup"]
_DEFAULT_HAV: float = _BUNDLE["default_haversine"]

# Disable xgboost feature-name validation for faster bare-array inference
if hasattr(_MODEL, "get_booster"):
    _MODEL.get_booster().feature_names = None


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

    is_rush_hour = int(
        (7 <= hour <= 9 and dow < 5) or (16 <= hour <= 19 and dow < 5)
    )
    is_weekend = int(dow >= 5)
    is_night = int(hour >= 22 or hour <= 5)

    x = np.array([[
        pu,
        do,
        hour,
        dow,
        ts.month,
        int(request["passenger_count"]),
        is_rush_hour,
        is_weekend,
        is_night,
        _PAIR_AVG.get((pu, do), _GLOBAL_MEAN),
        _PICKUP_AVG.get(pu, _GLOBAL_MEAN),
        _DROPOFF_AVG.get(do, _GLOBAL_MEAN),
        _HAVERSINE.get((pu, do), _DEFAULT_HAV),
    ]], dtype=np.float32)
    return float(_MODEL.predict(x)[0])
