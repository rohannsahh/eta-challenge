#!/usr/bin/env python
"""Approach 2: XGBoost with rich features.

Features added on top of baseline:
  - zone_pair_avg: historical mean duration for (pickup, dropoff) pair
  - haversine_km: straight-line distance between zone centroids
  - is_rush_hour: 7-9am or 4-7pm on weekdays
  - is_weekend: Saturday or Sunday
  - is_night: 10pm - 6am
  - pickup_zone_avg / dropoff_zone_avg: per-zone mean durations

Zone centroids computed from the NYC taxi zone shapefile (EPSG:4326).
All lookup tables are saved into model.pkl so predict.py needs no files.

Prerequisites:
    python data/download_data.py   # one-time, ~500 MB download
    pip install geopandas          # for centroid computation (train only)

Run:
    python baseline.py             # trains and saves model.pkl
"""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xgboost as xgb

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
SHAPEFILE = DATA_DIR / "taxi_zones" / "taxi_zones"

FEATURES = [
    "pickup_zone", "dropoff_zone",
    "hour", "dow", "month",
    "passenger_count",
    "is_rush_hour", "is_weekend", "is_night",
    "zone_pair_avg",
    "pickup_zone_avg", "dropoff_zone_avg",
    "haversine_km",
]

NYC_HOLIDAYS_2023 = {
    (1, 1), (1, 16), (2, 20), (5, 29), (6, 19),
    (7, 4), (9, 4), (10, 9), (11, 10), (11, 23), (12, 25),
}


def build_zone_centroids(shapefile_path: Path) -> dict[int, tuple[float, float]]:
    """Return {zone_id: (lat, lon)} computed from shapefile centroids.
    Centroids are computed in the projected CRS (EPSG:2263) for accuracy,
    then converted to lat/lon (EPSG:4326).
    """
    gdf = gpd.read_file(shapefile_path)  # EPSG:2263 (NY State Plane)
    centroids_proj = gdf.geometry.centroid  # accurate in projected CRS
    gdf_centroids = gpd.GeoDataFrame(geometry=centroids_proj, crs=gdf.crs).to_crs("EPSG:4326")
    return {
        int(gdf.loc[i, "LocationID"]): (float(gdf_centroids.geometry[i].y), float(gdf_centroids.geometry[i].x))
        for i in gdf.index
    }


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance in km between two lat/lon points."""
    R = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def build_haversine_lookup(centroids: dict) -> dict[tuple[int, int], float]:
    """Precompute haversine distance for all zone pairs seen in centroids."""
    zones = list(centroids.keys())
    lookup = {}
    for z1 in zones:
        for z2 in zones:
            lat1, lon1 = centroids[z1]
            lat2, lon2 = centroids[z2]
            lookup[(z1, z2)] = haversine(lat1, lon1, lat2, lon2)
    return lookup


def engineer_features(
    df: pd.DataFrame,
    pair_avg: dict,
    global_mean: float,
    pickup_avg: dict,
    dropoff_avg: dict,
    haversine_lookup: dict,
    default_haversine: float,
) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    hour = ts.dt.hour
    dow = ts.dt.dayofweek   # 0=Mon, 6=Sun
    month = ts.dt.month
    pu = df["pickup_zone"].astype(int)
    do = df["dropoff_zone"].astype(int)

    is_rush_hour = (
        ((hour >= 7) & (hour <= 9) & (dow < 5)) |
        ((hour >= 16) & (hour <= 19) & (dow < 5))
    ).astype("int8")
    is_weekend = (dow >= 5).astype("int8")
    is_night = ((hour >= 22) | (hour <= 5)).astype("int8")

    zpa = [pair_avg.get((p, d), global_mean) for p, d in zip(pu, do)]
    pua = [pickup_avg.get(p, global_mean) for p in pu]
    doa = [dropoff_avg.get(d, global_mean) for d in do]
    hav = [haversine_lookup.get((p, d), default_haversine) for p, d in zip(pu, do)]

    return pd.DataFrame({
        "pickup_zone":      pu.astype("int16"),
        "dropoff_zone":     do.astype("int16"),
        "hour":             hour.astype("int8"),
        "dow":              dow.astype("int8"),
        "month":            month.astype("int8"),
        "passenger_count":  df["passenger_count"].astype("int8"),
        "is_rush_hour":     is_rush_hour,
        "is_weekend":       is_weekend,
        "is_night":         is_night,
        "zone_pair_avg":    np.array(zpa, dtype="float32"),
        "pickup_zone_avg":  np.array(pua, dtype="float32"),
        "dropoff_zone_avg": np.array(doa, dtype="float32"),
        "haversine_km":     np.array(hav, dtype="float32"),
    })[FEATURES]


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(f"Missing {p.name}. Run `python data/download_data.py` first.")
    if not SHAPEFILE.exists():
        raise SystemExit("Missing taxi zone shapefile. Download taxi_zones.zip from the README link.")

    print("Building zone centroids from shapefile...")
    centroids = build_zone_centroids(SHAPEFILE)
    print(f"  {len(centroids)} zones with lat/lon centroids")

    print("Precomputing haversine distance lookup...")
    haversine_lookup = build_haversine_lookup(centroids)
    default_haversine = float(np.mean(list(haversine_lookup.values())))
    print(f"  {len(haversine_lookup):,} zone-pair distances computed")

    print("\nLoading training data...")
    t0 = time.time()
    train = pd.read_parquet(train_path)
    print(f"  {len(train):,} rows loaded in {time.time() - t0:.0f}s")

    print("\nBuilding lookup tables from training data...")
    global_mean = float(train["duration_seconds"].mean())
    pair_avg = (
        train.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"]
        .mean().to_dict()
    )
    pickup_avg = train.groupby("pickup_zone")["duration_seconds"].mean().to_dict()
    dropoff_avg = train.groupby("dropoff_zone")["duration_seconds"].mean().to_dict()
    print(f"  {len(pair_avg):,} zone pairs, global mean: {global_mean:.1f}s")

    print("\nEngineering features...")
    dev = pd.read_parquet(dev_path)
    X_train = engineer_features(train, pair_avg, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine)
    y_train = train["duration_seconds"].to_numpy()
    X_dev = engineer_features(dev, pair_avg, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine)
    y_dev = dev["duration_seconds"].to_numpy()
    print(f"  Features: {FEATURES}")

    print("\nTraining XGBoost...")
    model_xgb = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    t0 = time.time()
    model_xgb.fit(X_train, y_train, verbose=False)
    print(f"  trained in {time.time() - t0:.0f}s")

    preds = model_xgb.predict(X_dev)
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")

    # Bundle everything needed at inference into model.pkl
    bundle = {
        "model": model_xgb,
        "pair_avg": pair_avg,
        "global_mean": global_mean,
        "pickup_avg": pickup_avg,
        "dropoff_avg": dropoff_avg,
        "haversine_lookup": haversine_lookup,
        "default_haversine": default_haversine,
        "features": FEATURES,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
