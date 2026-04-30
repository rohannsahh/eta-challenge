#!/usr/bin/env python
"""Approach 6: Ensemble — LightGBM + Neural Net with Zone Embeddings.

Final prediction = 0.4 × lgbm_pred + 0.6 × nn_pred

The two models make different types of errors:
  - LightGBM: strong on zone-pair stats, weak on cross-zone spatial patterns
  - EtaNet:   strong on spatial patterns (embeddings), weaker on rare pairs
Blending cancels out each model's blind spots.

Both models are trained and saved together into a single model.pkl bundle.
Inference uses LightGBM directly + pure numpy for the NN — no extra deps.

Prerequisites:
    python data/download_data.py
    pip install torch geopandas lightgbm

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
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
SHAPEFILE = DATA_DIR / "taxi_zones" / "taxi_zones"

WEATHER_PATH = DATA_DIR / "weather_2023.parquet"

# Dense features fed into the MLP (zone IDs go through embeddings separately)
# Weather features (indices 21-26) are appended after the original 21 features
DENSE_FEATURES = [
    "hour", "dow", "month", "passenger_count",
    "is_rush_hour", "is_weekend", "is_night", "is_holiday",
    "hour_x_dow",
    "zone_pair_avg", "zone_pair_median", "zone_pair_count",
    "zone_pair_p25", "zone_pair_p75",
    "pickup_zone_avg", "dropoff_zone_avg",
    "haversine_km",
    "pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
    # Weather features
    "temp_c", "precip_mm", "wind_kph", "visibility_km", "is_rain", "is_snow",
]

MAX_ZONES  = 266   # zones 1-265, index 0 reserved for unknown
EMB_DIM    = 32
HIDDEN     = [256, 128, 64]
BATCH      = 131072  # larger batch on GPU
EPOCHS     = 30
LR         = 1e-3
TRAIN_ROWS = 20_000_000   # row-group sampled; avoids 4GB contiguous malloc OOM
NN_WEIGHT  = 0.6          # ensemble blend: final = NN_WEIGHT * nn + (1-NN_WEIGHT) * lgbm

# LightGBM features (23 base + 6 weather = 29 features)
LGB_FEATURES = [
    "pickup_zone", "dropoff_zone",
    "hour", "dow", "month", "passenger_count",
    "is_rush_hour", "is_weekend", "is_night", "is_holiday",
    "hour_x_dow",
    "zone_pair_avg", "zone_pair_median", "zone_pair_count",
    "zone_pair_p25", "zone_pair_p75",
    "pickup_zone_avg", "dropoff_zone_avg",
    "haversine_km",
    "pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
    "temp_c", "precip_mm", "wind_kph", "visibility_km", "is_rain", "is_snow",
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


def build_weather_lookups(weather_path: Path) -> tuple[dict, dict]:
    """Returns (hourly_lookup, climate_lookup).

    hourly_lookup:  {pandas Timestamp floored to hour: [temp_c, precip_mm, wind_kph, vis_km, is_rain, is_snow]}
    climate_lookup: {(month, hour): [avg_temp_c, avg_precip_mm, avg_wind_kph, avg_vis_km, rain_prob, snow_prob]}
    """
    # WMO weather codes: rain=51-67,80-82, snow=71-77,85-86, thunderstorm=95-99
    RAIN_CODES = set(range(51, 68)) | {80, 81, 82}
    SNOW_CODES = set(range(71, 78)) | {85, 86}

    wdf = pd.read_parquet(weather_path)
    wdf["time"] = pd.to_datetime(wdf["time"])
    wdf["is_rain"] = wdf["weathercode"].isin(RAIN_CODES).astype("float32")
    wdf["is_snow"] = wdf["weathercode"].isin(SNOW_CODES).astype("float32")

    hourly_lookup: dict = {}
    for row in wdf.itertuples(index=False):
        hourly_lookup[row.time] = [
            float(row.temp_c), float(row.precip_mm), float(row.wind_kph),
            float(row.visibility_km), float(row.is_rain), float(row.is_snow),
        ]

    # Climate averages by (month, hour_of_day) — used at inference for unseen dates
    wdf["month"] = wdf["time"].dt.month
    wdf["hour"]  = wdf["time"].dt.hour
    climate_df = wdf.groupby(["month", "hour"])[["temp_c", "precip_mm", "wind_kph", "visibility_km", "is_rain", "is_snow"]].mean()
    climate_lookup: dict = {
        (int(m), int(h)): row.tolist()
        for (m, h), row in climate_df.iterrows()
    }
    print(f"  Weather: {len(hourly_lookup):,} hourly entries, {len(climate_lookup)} climate buckets")
    return hourly_lookup, climate_lookup


def engineer_features(
    df: pd.DataFrame,
    pair_stats: dict,
    global_mean: float,
    pickup_avg: dict,
    dropoff_avg: dict,
    haversine_lookup: dict,
    default_haversine: float,
    centroids: dict,
    hourly_weather: dict,
    climate_weather: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Returns (pu_zones, do_zones, dense_array, lgb_df)."""
    ts = pd.to_datetime(df["requested_at"])
    hour = ts.dt.hour
    dow = ts.dt.dayofweek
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
    zp_mean   = np.array([pair_stats.get((p, d), default_stats)["mean"]   for p, d in zip(pu, do)], dtype="float32")
    zp_median = np.array([pair_stats.get((p, d), default_stats)["median"] for p, d in zip(pu, do)], dtype="float32")
    zp_count  = np.array([pair_stats.get((p, d), default_stats)["count"]  for p, d in zip(pu, do)], dtype="float32")
    zp_p25    = np.array([pair_stats.get((p, d), default_stats)["p25"]    for p, d in zip(pu, do)], dtype="float32")
    zp_p75    = np.array([pair_stats.get((p, d), default_stats)["p75"]    for p, d in zip(pu, do)], dtype="float32")
    pua = np.array([pickup_avg.get(p, global_mean) for p in pu], dtype="float32")
    doa = np.array([dropoff_avg.get(d, global_mean) for d in do], dtype="float32")
    hav = np.array([haversine_lookup.get((p, d), default_haversine) for p, d in zip(pu, do)], dtype="float32")

    default_coord = (40.7128, -74.0060)
    pu_lat = np.array([centroids.get(p, default_coord)[0] for p in pu], dtype="float32")
    pu_lon = np.array([centroids.get(p, default_coord)[1] for p in pu], dtype="float32")
    do_lat = np.array([centroids.get(d, default_coord)[0] for d in do], dtype="float32")
    do_lon = np.array([centroids.get(d, default_coord)[1] for d in do], dtype="float32")

    # Zone arrays (clamp to valid index range)
    pu_zones = np.clip(pu.to_numpy(), 0, MAX_ZONES - 1).astype("int32")
    do_zones = np.clip(do.to_numpy(), 0, MAX_ZONES - 1).astype("int32")

    # Weather features: look up exact hourly, fall back to climate average
    # Build one array per feature to avoid allocating a giant (N,6) intermediate
    ts_floored = ts.dt.floor("h")
    default_weather = [12.0, 0.0, 15.0, 10.0, 0.0, 0.0]  # fallback
    _wlookup = [
        hourly_weather.get(t, climate_weather.get((int(m), int(h)), default_weather))
        for t, m, h in zip(ts_floored, month, hour)
    ]
    temp_c        = np.array([w[0] for w in _wlookup], dtype="float32")
    precip_mm     = np.array([w[1] for w in _wlookup], dtype="float32")
    wind_kph      = np.array([w[2] for w in _wlookup], dtype="float32")
    visibility_km = np.array([w[3] for w in _wlookup], dtype="float32")
    is_rain       = np.array([w[4] for w in _wlookup], dtype="float32")
    is_snow       = np.array([w[5] for w in _wlookup], dtype="float32")
    del _wlookup

    # Pre-allocate to avoid peak memory from building a list of arrays
    N = len(df)
    dense = np.empty((N, len(DENSE_FEATURES)), dtype="float32")
    cols = [
        hour.to_numpy(), dow.to_numpy(), month.to_numpy(),
        df["passenger_count"].to_numpy(),      # int -> float32 on assignment
        is_rush_hour.to_numpy(),               # int8 -> float32 on assignment
        is_weekend.to_numpy(),
        is_night.to_numpy(),
        is_holiday.to_numpy(),
        hour_x_dow.to_numpy(),
        zp_mean, zp_median, zp_count, zp_p25, zp_p75,
        pua, doa, hav,
        pu_lat, pu_lon, do_lat, do_lon,
        temp_c, precip_mm, wind_kph, visibility_km, is_rain, is_snow,
    ]
    for i, col in enumerate(cols):
        dense[:, i] = col
    del cols

    # LightGBM DataFrame (23 base features + 6 weather = 29 features)
    lgb_df = pd.DataFrame({
        "pickup_zone":      pu.astype("int16"),
        "dropoff_zone":     do.astype("int16"),
        "hour":             hour.astype("int8"),
        "dow":              dow.astype("int8"),
        "month":            month.astype("int8"),
        "passenger_count":  df["passenger_count"].astype("int8").to_numpy(),
        "is_rush_hour":     is_rush_hour.astype("int8"),
        "is_weekend":       is_weekend.astype("int8"),
        "is_night":         is_night.astype("int8"),
        "is_holiday":       is_holiday.astype("int8"),
        "hour_x_dow":       hour_x_dow.astype("int16"),
        "zone_pair_avg":    dense[:, 9],
        "zone_pair_median": dense[:, 10],
        "zone_pair_count":  dense[:, 11],
        "zone_pair_p25":    dense[:, 12],
        "zone_pair_p75":    dense[:, 13],
        "pickup_zone_avg":  dense[:, 14],
        "dropoff_zone_avg": dense[:, 15],
        "haversine_km":     dense[:, 16],
        "pickup_lat":       dense[:, 17],
        "pickup_lon":       dense[:, 18],
        "dropoff_lat":      dense[:, 19],
        "dropoff_lon":      dense[:, 20],
        "temp_c":           dense[:, 21],
        "precip_mm":        dense[:, 22],
        "wind_kph":         dense[:, 23],
        "visibility_km":    dense[:, 24],
        "is_rain":          dense[:, 25],
        "is_snow":          dense[:, 26],
    })[LGB_FEATURES]

    return pu_zones, do_zones, dense, lgb_df


class EtaNet(nn.Module):
    """Small MLP with zone embeddings."""
    def __init__(self, n_zones: int, emb_dim: int, n_dense: int, hidden: list[int]):
        super().__init__()
        self.pu_emb = nn.Embedding(n_zones, emb_dim)
        self.do_emb = nn.Embedding(n_zones, emb_dim)
        in_dim = emb_dim * 2 + n_dense
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, pu: torch.Tensor, do: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self.pu_emb(pu), self.do_emb(do)], dim=1)
        return self.mlp(torch.cat([emb, x], dim=1)).squeeze(1)


def extract_weights(model: EtaNet) -> dict:
    """Extract model weights as numpy arrays for torch-free inference."""
    weights: dict = {
        "pu_emb": model.pu_emb.weight.detach().cpu().numpy(),  # (n_zones, emb_dim)
        "do_emb": model.do_emb.weight.detach().cpu().numpy(),
        "mlp_W": [],
        "mlp_b": [],
    }
    for module in model.mlp:
        if isinstance(module, nn.Linear):
            weights["mlp_W"].append(module.weight.detach().cpu().numpy().T)  # (in, out)
            weights["mlp_b"].append(module.bias.detach().cpu().numpy())
    return weights


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(f"Missing {p.name}. Run `python data/download_data.py` first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    print("\nBuilding zone centroids from shapefile...")
    centroids = build_zone_centroids(SHAPEFILE)
    print(f"  {len(centroids)} zones with lat/lon centroids")

    print("Precomputing haversine distance lookup...")
    haversine_lookup = build_haversine_lookup(centroids)
    default_haversine = float(np.mean(list(haversine_lookup.values())))
    print(f"  {len(haversine_lookup):,} zone-pair distances computed")

    print("\nLoading training data...")
    t0 = time.time()
    pf = pq.ParquetFile(train_path)
    total_rows = pf.metadata.num_rows
    if TRAIN_ROWS and total_rows > TRAIN_ROWS:
        # Stream in 500k-row batches and subsample each — avoids any large contiguous alloc
        sample_rate = (TRAIN_ROWS * 1.5) / total_rows
        chunks = []
        rng = np.random.default_rng(42)
        for batch in pf.iter_batches(batch_size=500_000):
            df_chunk = batch.to_pandas()
            mask = rng.random(len(df_chunk)) < sample_rate
            chunks.append(df_chunk[mask])
        train = pd.concat(chunks, ignore_index=True)
        if len(train) > TRAIN_ROWS:
            train = train.sample(n=TRAIN_ROWS, random_state=42).reset_index(drop=True)
        print(f"  {total_rows:,} total rows; sampled {len(train):,} in {time.time()-t0:.0f}s")
    else:
        train = pf.read().to_pandas()
        print(f"  {len(train):,} rows loaded in {time.time() - t0:.0f}s")

    print("\nBuilding lookup tables...")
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

    print("\nLoading weather data...")
    hourly_weather, climate_weather = build_weather_lookups(WEATHER_PATH)

    print("\nEngineering features...")
    y_train = train["duration_seconds"].to_numpy(dtype="float32")
    pu_tr, do_tr, X_tr, X_lgb_tr = engineer_features(train, pair_stats, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine, centroids, hourly_weather, climate_weather)
    del train  # free ~4GB RAM before loading dev

    dev = pd.read_parquet(dev_path)
    y_dev = dev["duration_seconds"].to_numpy(dtype="float32")
    pu_dv, do_dv, X_dv, X_lgb_dv = engineer_features(dev, pair_stats, global_mean, pickup_avg, dropoff_avg, haversine_lookup, default_haversine, centroids, hourly_weather, climate_weather)
    del dev
    print(f"  Train: {len(y_train):,} rows, {X_tr.shape[1]} dense features")

    # Normalize dense features
    feat_mean = X_tr.mean(axis=0)
    feat_std  = np.maximum(X_tr.std(axis=0), 1e-6)
    X_tr_n = ((X_tr - feat_mean) / feat_std).astype("float32")
    X_dv_n = ((X_dv - feat_mean) / feat_std).astype("float32")

    # Normalize target
    y_mean = float(y_train.mean())
    y_std  = float(y_train.std())
    y_tr_n = ((y_train - y_mean) / y_std).astype("float32")

    print("\nBuilding DataLoader...")
    dataset = TensorDataset(
        torch.from_numpy(pu_tr),
        torch.from_numpy(do_tr),
        torch.from_numpy(X_tr_n),
        torch.from_numpy(y_tr_n),
    )
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    print("\nTraining EtaNet...")
    model = EtaNet(MAX_ZONES, EMB_DIM, X_tr.shape[1], HIDDEN).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5, verbose=True)
    criterion = nn.HuberLoss(delta=1.0)  # delta in normalized units (~y_std seconds)

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for pu_b, do_b, x_b, y_b in loader:
            pu_b, do_b, x_b, y_b = pu_b.to(device), do_b.to(device), x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            pred = model(pu_b, do_b, x_b)
            loss = criterion(pred, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        scheduler.step(avg_loss)
        print(f"  Epoch {epoch:2d}/{EPOCHS}  loss={avg_loss:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")

    print(f"  Training time: {time.time() - t0:.0f}s")

    # Evaluate on dev
    model.eval()
    with torch.no_grad():
        pu_t = torch.from_numpy(pu_dv).to(device)
        do_t = torch.from_numpy(do_dv).to(device)
        x_t  = torch.from_numpy(X_dv_n).to(device)
        pred_n = model(pu_t, do_t, x_t).cpu().numpy()
    nn_preds = pred_n * y_std + y_mean
    nn_mae = float(np.mean(np.abs(nn_preds - y_dev)))
    print(f"  NN Dev MAE: {nn_mae:.1f}s")

    # Train LightGBM on full 10M subsample
    print("\nTraining LightGBM...")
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
    model_lgb.fit(X_lgb_tr, y_train)
    print(f"  trained in {time.time() - t0:.0f}s")
    lgb_preds = model_lgb.predict(X_lgb_dv)
    lgb_mae = float(np.mean(np.abs(lgb_preds - y_dev)))
    print(f"  LGB Dev MAE: {lgb_mae:.1f}s")

    # Ensemble blend
    ensemble_preds = NN_WEIGHT * nn_preds + (1 - NN_WEIGHT) * lgb_preds
    mae = float(np.mean(np.abs(ensemble_preds - y_dev)))
    print(f"\nEnsemble Dev MAE: {mae:.1f} seconds  (nn={NN_WEIGHT:.1f}, lgb={1-NN_WEIGHT:.1f})")

    # Extract weights for numpy inference
    nn_weights = extract_weights(model)
    nn_weights["feat_mean"] = feat_mean
    nn_weights["feat_std"]  = feat_std
    nn_weights["y_mean"]    = y_mean
    nn_weights["y_std"]     = y_std

    bundle = {
        "type": "ensemble",
        "nn_weights": nn_weights,
        "lgb_model": model_lgb,
        "nn_weight": NN_WEIGHT,
        "pair_stats": pair_stats,
        "global_mean": global_mean,
        "pickup_avg": pickup_avg,
        "dropoff_avg": dropoff_avg,
        "haversine_lookup": haversine_lookup,
        "default_haversine": default_haversine,
        "centroids": centroids,
        "dense_features": DENSE_FEATURES,
        "lgb_features": LGB_FEATURES,
        "climate_weather": climate_weather,   # {(month, hour): [temp_c, precip_mm, wind_kph, vis_km, is_rain, is_snow]}
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
