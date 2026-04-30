"""Submission interface — this is what Gobblecube's grader imports.

Approach 7: GPU-trained NN + LightGBM ensemble with weather features.
  prediction = _NN_WEIGHT * nn_pred + (1 - _NN_WEIGHT) * lgb_pred

NN inference: pure numpy forward pass (no torch needed).
LightGBM inference: standard lgb model.predict().
Weather: climate averages by (month, hour) — no external API calls needed.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_W = _BUNDLE["nn_weights"]
_LGB = _BUNDLE.get("lgb_model")
_NN_WEIGHT: float = 1.0   # NN alone beats the ensemble (267.8s vs 274.9s on dev)
_PAIR_STATS: dict = _BUNDLE["pair_stats"]
_GLOBAL_MEAN: float = _BUNDLE["global_mean"]
_PICKUP_AVG: dict = _BUNDLE["pickup_avg"]
_DROPOFF_AVG: dict = _BUNDLE["dropoff_avg"]
_HAVERSINE: dict = _BUNDLE["haversine_lookup"]
_DEFAULT_HAV: float = _BUNDLE["default_haversine"]
_CENTROIDS: dict = _BUNDLE["centroids"]
_LGB_FEATURES: list = _BUNDLE.get("lgb_features", [])
_CLIMATE: dict = _BUNDLE.get("climate_weather", {})  # {(month, hour): [temp_c, precip_mm, wind_kph, vis_km, is_rain, is_snow]}
_DEFAULT_WEATHER = [12.0, 0.0, 15.0, 10.0, 0.0, 0.0]

_DEFAULT_COORD = (40.7128, -74.0060)
_NYC_HOLIDAYS = {
    (1, 1), (1, 16), (2, 20), (5, 29), (6, 19),
    (7, 4), (9, 4), (10, 9), (11, 10), (11, 23), (12, 25),
}
_DEFAULT_STATS = {
    "mean": _GLOBAL_MEAN, "median": _GLOBAL_MEAN,
    "count": 0, "p25": _GLOBAL_MEAN, "p75": _GLOBAL_MEAN,
}
_MAX_ZONES = 266


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _nn_forward(pu_idx: int, do_idx: int, dense_raw: np.ndarray) -> float:
    """Pure-numpy forward pass through EtaNet weights."""
    x = (dense_raw - _W["feat_mean"]) / _W["feat_std"]
    pu_emb = _W["pu_emb"][pu_idx]
    do_emb = _W["do_emb"][do_idx]
    h = np.concatenate([pu_emb, do_emb, x])
    for i, (W, b) in enumerate(zip(_W["mlp_W"], _W["mlp_b"])):
        h = h @ W + b
        if i < len(_W["mlp_W"]) - 1:
            h = _relu(h)
    return float(h[0]) * _W["y_std"] + _W["y_mean"]


def predict(request: dict) -> float:
    """Predict trip duration in seconds."""
    ts = datetime.fromisoformat(request["requested_at"])
    pu = int(request["pickup_zone"])
    do = int(request["dropoff_zone"])
    hour  = ts.hour
    dow   = ts.weekday()
    month = ts.month

    is_rush_hour = int((7 <= hour <= 9 and dow < 5) or (16 <= hour <= 19 and dow < 5))
    is_weekend   = int(dow >= 5)
    is_night     = int(hour >= 22 or hour <= 5)
    is_holiday   = int((month, ts.day) in _NYC_HOLIDAYS)
    hour_x_dow   = hour * 7 + dow

    stats    = _PAIR_STATS.get((pu, do), _DEFAULT_STATS)
    pu_coord = _CENTROIDS.get(pu, _DEFAULT_COORD)
    do_coord = _CENTROIDS.get(do, _DEFAULT_COORD)
    hav      = _HAVERSINE.get((pu, do), _DEFAULT_HAV)
    pua      = _PICKUP_AVG.get(pu, _GLOBAL_MEAN)
    doa      = _DROPOFF_AVG.get(do, _GLOBAL_MEAN)

    # Weather: climate averages by (month, hour) — no external call needed
    weath = _CLIMATE.get((month, hour), _DEFAULT_WEATHER)
    temp_c, precip_mm, wind_kph, visibility_km, is_rain, is_snow = weath

    # Shared feature values
    dense = np.array([
        hour, dow, month, float(request["passenger_count"]),
        is_rush_hour, is_weekend, is_night, is_holiday,
        hour_x_dow,
        stats["mean"], stats["median"], stats["count"], stats["p25"], stats["p75"],
        pua, doa, hav,
        pu_coord[0], pu_coord[1],
        do_coord[0], do_coord[1],
        temp_c, precip_mm, wind_kph, visibility_km, is_rain, is_snow,
    ], dtype="float32")

    # NN prediction
    pu_idx = min(max(pu, 0), _MAX_ZONES - 1)
    do_idx = min(max(do, 0), _MAX_ZONES - 1)
    nn_pred = _nn_forward(pu_idx, do_idx, dense)

    # LightGBM prediction (only if ensemble model is loaded)
    if _LGB is not None and _LGB_FEATURES:
        import pandas as pd
        lgb_row = pd.DataFrame([{
            "pickup_zone": pu, "dropoff_zone": do,
            "hour": hour, "dow": dow, "month": month,
            "passenger_count": int(request["passenger_count"]),
            "is_rush_hour": is_rush_hour, "is_weekend": is_weekend,
            "is_night": is_night, "is_holiday": is_holiday,
            "hour_x_dow": hour_x_dow,
            "zone_pair_avg": stats["mean"], "zone_pair_median": stats["median"],
            "zone_pair_count": stats["count"], "zone_pair_p25": stats["p25"],
            "zone_pair_p75": stats["p75"],
            "pickup_zone_avg": pua, "dropoff_zone_avg": doa,
            "haversine_km": hav,
            "pickup_lat": pu_coord[0], "pickup_lon": pu_coord[1],
            "dropoff_lat": do_coord[0], "dropoff_lon": do_coord[1],
            "temp_c": temp_c, "precip_mm": precip_mm, "wind_kph": wind_kph,
            "visibility_km": visibility_km, "is_rain": is_rain, "is_snow": is_snow,
        }])[_LGB_FEATURES]
        lgb_pred = float(_LGB.predict(lgb_row)[0])
    else:
        lgb_pred = nn_pred

    return float(_NN_WEIGHT * nn_pred + (1 - _NN_WEIGHT) * lgb_pred)


