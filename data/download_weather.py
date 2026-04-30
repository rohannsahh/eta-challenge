#!/usr/bin/env python
"""Download hourly NYC weather for 2023–Jan 2024 from Open-Meteo (free, no API key).

Saves data/weather_2023.parquet with columns:
  time, temp_c, precip_mm, wind_kph, visibility_km, weathercode

Run once before training:
    python data/download_weather.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).parent / "weather_2023.parquet"

# NYC lat/lon (midpoint between JFK and LGA)
LAT = 40.7128
LON = -74.0060

URL = "https://archive-api.open-meteo.com/v1/archive"
PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": "2023-01-01",
    "end_date": "2024-01-31",   # covers train + potential 2024 eval overlap
    "hourly": "temperature_2m,precipitation,windspeed_10m,visibility,weathercode",
    "timezone": "America/New_York",
    "wind_speed_unit": "kmh",
}

print("Downloading NYC hourly weather 2023–Jan 2024 from Open-Meteo...")
r = requests.get(URL, params=PARAMS, timeout=120)
r.raise_for_status()

hourly = r.json()["hourly"]
df = pd.DataFrame({
    "time":           pd.to_datetime(hourly["time"]),
    "temp_c":         hourly["temperature_2m"],
    "precip_mm":      hourly["precipitation"],
    "wind_kph":       hourly["windspeed_10m"],
    "visibility_km":  [v / 1000.0 if v is not None else 10.0 for v in hourly["visibility"]],
    "weathercode":    hourly["weathercode"],
})

# Fill any nulls with forward-fill then column median
df = df.ffill().fillna({
    "temp_c": 12.0, "precip_mm": 0.0,
    "wind_kph": 15.0, "visibility_km": 10.0, "weathercode": 0,
})

df.to_parquet(OUT, index=False)
print(f"Saved {len(df):,} hourly rows → {OUT}")
print(df.head(3).to_string())
