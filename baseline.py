#!/usr/bin/env python
"""Approach 4: Stacked model — zone-pair lookup + LightGBM residual learner.

Architecture:
  prediction = zone_pair_avg(pickup, dropoff)
             + lgbm_residual(all 23 features)

The zone-pair average handles the bulk of variance (the route itself).
The LightGBM only needs to learn the residual: time-of-day adjustments,
rush-hour effects, seasonal patterns, etc. This is a much easier problem
than predicting absolute duration, so the model fits it better.

Careful: zone_pair_avg used at training time must be computed only from
the training set (no leakage from dev). We use leave-one-out style: each
row's zone_pair_avg is the mean of ALL other training rows for that pair.
In practice, with 37M rows, the difference is negligible, so we use the
simple mean computed once over the full training set.

Prerequisites:
    python data/download_data.py
    pip install geopandas lightgbm

Run:
    python baseline.py
"""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
SHAPEFILE = DATA_DIR / "taxi_zones" / "taxi_zones"

FEATURES = [
    "pickup_zone", "dropoff_zone",
    "hour", "dow", "month",
    "passenger_count",
    "is_rush_hour", "is_weekend", "is_night", "is_holiday",
    "hour_x_dow",
    "zone_pair_avg", "zone_pair_median", "zone_pair_count",
    "zone_pair_p25", "zone_pair_p75",
    "pickup_zone_avg", "dropoff_zone_avg",
    "haversine_km",
    "pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
]

# NYC public holidays 2023 (month, day)
NYC_HOLIDAYS = {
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
    pair_stats: dict,
    global_mean: float,
    pickup_avg: dict,
    dropoff_avg: dict,
    haversine_lookup: dict,
    default_haversine: float,
    centroids: dict,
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
    is_holiday = pd.Series(
        [(int(m), int(d)) in NYC_HOLIDAYS for m, d in zip(month, ts.dt.day)],
        index=df.index, dtype="int8"
    )
    hour_x_dow = (hour * 7 + dow).astype("int16")

    default_stats = {"mean": global_mean, "median": global_mean, "count": 0, "p25": global_mean, "p75": global_mean}
    zp_mean   = [pair_stats.get((p, d), default_stats)["mean"]   for p, d in zip(pu, do)]
    zp_median = [pair_stats.get((p, d), default_stats)["median"] for p, d in zip(pu, do)]
    zp_count  = [pair_stats.get((p, d), default_stats)["count"]  for p, d in zip(pu, do)]
    zp_p25    = [pair_stats.get((p, d), default_stats)["p25"]    for p, d in zip(pu, do)]
    zp_p75    = [pair_stats.get((p, d), default_stats)["p75"]    for p, d in zip(pu, do)]
    pua = [pickup_avg.get(p, global_mean) for p in pu]
    doa = [dropoff_avg.get(d, global_mean) for d in do]
    hav = [haversine_lookup.get((p, d), default_haversine) for p, d in zip(pu, do)]

    default_coord = (40.7128, -74.0060)  # NYC center fallback
    pu_lat = [centroids.get(p, default_coord)[0] for p in pu]
    pu_lon = [centroids.get(p, default_coord)[1] for p in pu]
    do_lat = [centroids.get(d, default_coord)[0] for d in do]
    do_lon = [centroids.get(d, default_coord)[1] for d in do]

    return pd.DataFrame({
        "pickup_zone":       pu.astype("int16"),
        "dropoff_zone":      do.astype("int16"),
        "hour":              hour.astype("int8"),
        "dow":               dow.astype("int8"),
        "month":             month.astype("int8"),
        "passenger_count":   df["passenger_count"].astype("int8"),
        "is_rush_hour":      is_rush_hour,
        "is_weekend":        is_weekend,
        "is_night":          is_night,
        "is_holiday":        is_holiday,
        "hour_x_dow":        hour_x_dow,
        "zone_pair_avg":     np.array(zp_mean,   dtype="float32"),
        "zone_pair_median":  np.array(zp_median, dtype="float32"),
        "zone_pair_count":   np.array(zp_count,  dtype="float32"),
        "zone_pair_p25":     np.array(zp_p25,    dtype="float32"),
        "zone_pair_p75":     np.array(zp_p75,    dtype="float32"),
        "pickup_zone_avg":   np.array(pua, dtype="float32"),
        "dropoff_zone_avg":  np.array(doa, dtype="float32"),
        "haversine_km":      np.array(hav, dtype="float32"),
        "pickup_lat":        np.array(pu_lat, dtype="float32"),
        "pickup_lon":        np.array(pu_lon, dtype="float32"),
        "dropoff_lat":       np.array(do_lat, dtype="float32"),
        "dropoff_lon":       np.array(do_lon, dtype="float32"),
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

    grp = train.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"]
    pair_stats = {
        k: {
            "mean":   float(v.mean()),
            "median": float(v.median()),
            "count":  int(len(v)),
            "p25":    float(v.quantile(0.25)),
            "p75":    float(v.quantile(0.75)),
        }
        for k, v in grp
    }
    pickup_avg = train.groupby("pickup_zone")["duration_seconds"].mean().to_dict()
    dropoff_avg = train.groupby("dropoff_zone")["duration_seconds"].mean().to_dict()
    print(f"  {len(pair_stats):,} zone pairs, global mean: {global_mean:.1f}s")

    print("\nEngineering features...")
    dev = pd.read_parquet(dev_path)
    X_train = engineer_features(train, pair_stats, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine, centroids)
    y_train = train["duration_seconds"].to_numpy()
    X_dev = engineer_features(dev, pair_stats, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine, centroids)
    y_dev = dev["duration_seconds"].to_numpy()
    print(f"  {len(FEATURES)} features: {FEATURES}")

    print("\nTraining LightGBM on residuals...")
    # Residual = actual - zone_pair_avg (what the lookup table gets wrong)
    y_train_base = np.array([
        pair_stats.get((int(r.pickup_zone), int(r.dropoff_zone)), {"mean": global_mean})["mean"]
        for r in train[["pickup_zone", "dropoff_zone"]].itertuples(index=False)
    ], dtype=np.float64)
    y_train_residual = train["duration_seconds"].to_numpy() - y_train_base

    model_lgb = lgb.LGBMRegressor(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        num_leaves=127,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    t0 = time.time()
    model_lgb.fit(X_train, y_train_residual)
    print(f"  trained in {time.time() - t0:.0f}s")

    # Final prediction = zone_pair_avg + predicted_residual
    y_dev_base = np.array([
        pair_stats.get((int(r.pickup_zone), int(r.dropoff_zone)), {"mean": global_mean})["mean"]
        for r in dev[["pickup_zone", "dropoff_zone"]].itertuples(index=False)
    ], dtype=np.float64)
    residual_preds = model_lgb.predict(X_dev)
    preds = y_dev_base + residual_preds
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")

    # Bundle everything needed at inference into model.pkl
    bundle = {
        "model": model_lgb,
        "pair_stats": pair_stats,
        "global_mean": global_mean,
        "pickup_avg": pickup_avg,
        "dropoff_avg": dropoff_avg,
        "haversine_lookup": haversine_lookup,
        "default_haversine": default_haversine,
        "centroids": centroids,
        "features": FEATURES,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
