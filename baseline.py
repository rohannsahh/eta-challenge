#!/usr/bin/env python
"""Approach 1: Zone-pair historical average lookup.

For each (pickup_zone, dropoff_zone) pair seen in training, store the mean
duration. At inference, look it up. Unseen pairs fall back to the global mean.

No ML, no training loop — just groupby + mean.

Prerequisites:
    python data/download_data.py   # one-time, ~500 MB download

Run:
    python baseline.py             # builds and saves model.pkl
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(
                f"Missing {p.name}. Run `python data/download_data.py` first."
            )

    print("Loading training data...")
    t0 = time.time()
    train = pd.read_parquet(train_path, columns=["pickup_zone", "dropoff_zone", "duration_seconds"])
    print(f"  {len(train):,} rows loaded in {time.time() - t0:.0f}s")

    print("\nComputing zone-pair averages...")
    global_mean = float(train["duration_seconds"].mean())
    pair_avg = (
        train.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"]
        .mean()
        .to_dict()
    )
    print(f"  {len(pair_avg):,} unique zone pairs found")
    print(f"  global mean duration: {global_mean:.1f}s")

    # Evaluate on dev set
    print("\nEvaluating on dev set...")
    dev = pd.read_parquet(dev_path, columns=["pickup_zone", "dropoff_zone", "duration_seconds"])
    preds = [
        pair_avg.get((int(row.pickup_zone), int(row.dropoff_zone)), global_mean)
        for row in dev.itertuples(index=False)
    ]
    mae = float(np.mean(np.abs(np.array(preds) - dev["duration_seconds"].to_numpy())))
    print(f"Dev MAE: {mae:.1f} seconds")

    # Save model — a plain dict, no ML library needed at inference
    model = {
        "zone_pair_avg": pair_avg,
        "global_mean": global_mean,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
