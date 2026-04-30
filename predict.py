"""Submission interface — this is what Gobblecube's grader imports.

The grader will call `predict` once per held-out request. The signature below
is fixed; everything else (model type, preprocessing, etc.) is yours to change.

Approach 1: Zone-pair historical average lookup.
Looks up the mean historical duration for the (pickup_zone, dropoff_zone) pair.
Falls back to global mean for unseen pairs.
"""

from __future__ import annotations

import pickle
from pathlib import Path

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _MODEL = pickle.load(_f)

_PAIR_AVG: dict = _MODEL["zone_pair_avg"]
_GLOBAL_MEAN: float = _MODEL["global_mean"]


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
    key = (int(request["pickup_zone"]), int(request["dropoff_zone"]))
    return float(_PAIR_AVG.get(key, _GLOBAL_MEAN))
