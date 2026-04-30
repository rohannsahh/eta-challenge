"""Submission interface — this is what Gobblecube's grader imports.

Approach 5: Neural Network with Zone Embeddings.
Inference is pure numpy — no PyTorch needed in the Docker image.
  1. Build 21 dense features (same as training)
  2. Normalize using saved feat_mean / feat_std
  3. Look up pickup_zone and dropoff_zone embeddings (numpy arrays)
  4. Concatenate embeddings + dense → forward pass through MLP weights
  5. Denormalize output
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _BUNDLE = pickle.load(_f)

_W = _BUNDLE["nn_weights"]        # numpy weight dict
_PAIR_STATS: dict = _BUNDLE["pair_stats"]
_GLOBAL_MEAN: float = _BUNDLE["global_mean"]
_PICKUP_AVG: dict = _BUNDLE["pickup_avg"]
_DROPOFF_AVG: dict = _BUNDLE["dropoff_avg"]
_HAVERSINE: dict = _BUNDLE["haversine_lookup"]
_DEFAULT_HAV: float = _BUNDLE["default_haversine"]
_CENTROIDS: dict = _BUNDLE["centroids"]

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
    # Normalize dense features
    x = (dense_raw - _W["feat_mean"]) / _W["feat_std"]
    # Embeddings
    pu_emb = _W["pu_emb"][pu_idx]  # (32,)
    do_emb = _W["do_emb"][do_idx]  # (32,)
    h = np.concatenate([pu_emb, do_emb, x])  # (85,)
    # MLP forward: all layers except last use ReLU
    for i, (W, b) in enumerate(zip(_W["mlp_W"], _W["mlp_b"])):
        h = h @ W + b
        if i < len(_W["mlp_W"]) - 1:
            h = _relu(h)
    # Denormalize
    return float(h[0]) * _W["y_std"] + _W["y_mean"]


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,
            "dropoff_zone":    int,
            "requested_at":    str,  # ISO 8601
            "passenger_count": int,
        }
    """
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

    dense = np.array([
        hour, dow, month, float(request["passenger_count"]),
        is_rush_hour, is_weekend, is_night, is_holiday,
        hour_x_dow,
        stats["mean"], stats["median"], stats["count"], stats["p25"], stats["p75"],
        _PICKUP_AVG.get(pu, _GLOBAL_MEAN),
        _DROPOFF_AVG.get(do, _GLOBAL_MEAN),
        _HAVERSINE.get((pu, do), _DEFAULT_HAV),
        pu_coord[0], pu_coord[1],
        do_coord[0], do_coord[1],
    ], dtype="float32")

    pu_idx = min(max(pu, 0), _MAX_ZONES - 1)
    do_idx = min(max(do, 0), _MAX_ZONES - 1)
    return _nn_forward(pu_idx, do_idx, dense)

