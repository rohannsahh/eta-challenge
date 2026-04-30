# The ETA Challenge

*A Gobblecube take-home: build the ride-hailing ETA engine.*

---

## The Problem

You've just joined the forecasting team at a ride-hailing company.

Every time a rider opens the app, they see an ETA: *"Your driver arrives in 4 minutes. Trip takes 18 minutes."* That number is the difference between a happy rider and a cancelled trip. It's the difference between a driver earning and a driver idling. Every second of prediction error, at scale, costs real money.

Your job: given a ride request and a year of historical trips, predict the ride duration as accurately as you can.

This is a problem real companies pay serious money to solve. We want to see how you approach it.

---

## What You Ship

A Python function:

```python
def predict(request: dict) -> float:
    """
    Input:  {
        "pickup_zone":     int,   # NYC taxi zone, 1-265
        "dropoff_zone":    int,
        "requested_at":    str,   # ISO 8601 datetime
        "passenger_count": int
    }
    Output: predicted trip duration in seconds (float)
    """
```

Packaged as a GitHub repo containing:

- `predict.py` exposing the function above
- A `Dockerfile` that builds your submission in under 10 minutes
- Your trained model weights (`model.pkl` or equivalent)
- A `README.md` describing your approach

**Constraints:**

- Inference ≤ 200 ms per request on CPU
- Total Docker image ≤ 2.5 GB (the reference baseline builds to ~2.02 GB because xgboost pulls scipy/nccl)
- No external API calls at inference time

---

## The Data

We use **real public NYC Yellow Taxi trip records**.

- **Train**: 11.5 months of 2023 (~37M trips after cleaning)
- **Dev**: last 2 weeks of 2023 (~1M trips, for your local scoring)
- **Eval**: 50k trips from a held-out 2024 slice. Kept by us, never distributed. This is what we grade on.

You download Train and Dev via `python data/download_data.py`. The schema lives in `data/schema.md`.

---

## Scoring

**Your score = Mean Absolute Error (MAE), in seconds, on the held-out Eval set.**

Lower is better. We run your Docker image in a sandbox, stream eval requests through it, and compute MAE. One number, one leaderboard, no subjective judging.

For reference, measured on the Dev set:

| Approach | Dev MAE |
|---|---|
| Predict the global mean | ~580 s |
| Zone-pair averages (10 lines, no ML) | ~300 s |
| **GBT baseline (this repo, intentionally naive)** | **~350 s** |

Use Dev as a self-check. Baseline scores ~351 s on Dev and ~367 s on
Eval, a ~15 s gap because Eval is a held-out winter-holiday slice that
skews slightly harder than Dev. Budget for a similar small loss when we
grade on Eval. Beat the baseline by as much as you can. There's no
posted target; we'll tell you how your number stacks up.

You may notice the naive GBT baseline actually loses to a 10-line zone-pair
lookup. That's not a bug in the starter; it's the first thing worth
understanding before you start training anything fancy.

---

## Submission

- Send us the repo URL when your submission is something you'd put
  your name on.
- One submission per candidate. Do not share work with other candidates.

---

## Rules

- Use any open-source model, library, or dataset you like
- Use any paid LLM API (Claude, GPT, Gemini) during development. We encourage it.
- Your **final submission must not** make external API calls at inference time
- Do not use the 2024 eval set anywhere in training
- Do not use proprietary data from any ride-hailing company

---

## Baseline Submission

```bash
git clone https://github.com/gobblecube-hiring/arena
cd arena/eta-challenge-starter

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# ~500 MB download, one-time
python data/download_data.py

# Trains in ~5 min on a laptop CPU, writes model.pkl
python baseline.py

# Scores on Dev
python grade.py
```

What's in the repo:

- `baseline.py`: a gradient-boosted tree on 6 features (pickup zone, dropoff zone, hour of day, day of week, month, passenger count). This is the bar to beat.
- `predict.py`: the submission interface. Signature is fixed; internals are yours.
- `grade.py`: the exact scoring logic we run. Validate locally before submitting.
- `data/download_data.py`: fetches NYC TLC data and builds train/dev splits.
- `Dockerfile`: reference build. Extend as needed.
- `tests/test_submission.py`: smoke tests for the submission contract.

Your job is to ship something better than `baseline.py`.

---

## FAQ

**Is this hard?**
Yes. The baseline is deliberately honest. Meaningfully beating it takes focus and good engineering judgment.

**What AI tooling should I use?**
Whatever helps you ship. Claude Code is our in-house default and the
fastest path we've seen on these challenges, but Cursor, Aider, Copilot,
ChatGPT, direct API calls, or no LLM at all are all fine. The role is
about shipping fast with AI pair-programming generally, not about any
one tool. Your git history is part of the signal. We read commits, not
just the final state. Real iteration with AI help looks different from a
polished from-scratch dump.

**I've never trained a deep learning model. Should I apply?**
Yes. The baseline is CPU-only and you can beat it without a neural network. Solid feature engineering and a tabular model will get you a meaningful improvement. The strongest approaches to this type of problem typically use deep learning, though, so the strongest entries usually pick it up along the way. That's the point of the challenge.

**What if I don't have access to a GPU?**
You can submit a valid entry without one. The baseline is CPU-only. Strong submissions may require GPU training, though, and free-tier notebook environments (Kaggle, Colab, Lightning.ai) each offer ~30 GPU-hours per week, which has typically been enough. More detail in §6.3.

**What do you actually care about?**
Your final score, your README, and your git log, roughly in that order. A clean submission with a thoughtful write-up will beat a slightly better score with no explanation.

**Can I collaborate with a friend?**
No. Individual submissions only.

**What order do I run things in?**

1. `python data/download_data.py` (one-time, ~500 MB)
2. `python baseline.py` (produces `model.pkl`)
3. `python grade.py` (validates on Dev, prints MAE)
4. `docker build -t my-eta .` (packages for submission)
5. `docker run --rm -v $(pwd)/data:/work my-eta /work/dev.parquet /work/preds.csv` (test grader pathway)

---

## 6. Resources

### 6.1 Libraries we've seen work well
`pandas`, `numpy`, `polars`, `scikit-learn`, `xgboost`, `lightgbm`, `torch`, `transformers`, `pytorch-lightning`, `geopandas`, `osrm-backend`.

### 6.2 Datasets you may find useful
- NYC TLC trip records (included via `download_data.py`)
- NYC taxi zone shapefile (for centroid coords): https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
- NOAA hourly weather for JFK/LGA/NYC: https://www.ncei.noaa.gov/access/services/data/v1
- OpenStreetMap road network for NYC (free)

### 6.3 Compute

The baseline trains in about 5 minutes on a laptop CPU. You do not need a GPU to submit a valid entry.

Deep-learning approaches benefit substantially from GPU training.

If you don't have one: free-tier notebook environments (Kaggle, Colab, Lightning.ai) each offer ~30 GPU-hours per week, which has typically been enough compute. How you use that compute is part of the test.

### 6.4 Things that will disqualify you
- Using the 2024 eval set during training
- Submitting something that does not run in our sandbox
- Hardcoding per-request predictions (we fuzz requests)
- Scraping a real ride-hailing company's API

---

## What We Actually Care About

We are **not** hiring a specialist ride-hailing ML engineer. We don't run a ride-hailing company. We use this problem because it's well-defined, has open data, and is outside our business.

What we're hiring for: **an engineer who can pick up a problem they've never seen before, pair effectively with modern AI tooling, and ship something that works.** The ETA problem is just an excuse to watch you do that.

Your submission tells us three things:

1. **Do you ship?** The number on the leaderboard.
2. **Can you learn fast?** Your git log shows the trajectory. First commits usually look nothing like final commits.
3. **Can you reason about a problem that isn't handed to you as a spec?** Your README explains what you tried, what failed, and what the next experiment would be if you kept going.

You don't need an ML background to do well here. The difference is rarely background. It's almost always mindset.

Good luck. We're excited to see what you ship.

---

*Submit your repo URL to agentic-hiring@gobblecube.ai. Questions welcome at the same address.*

---

---

# Development Log: What We Tried, What Broke, What Worked

This section documents every approach taken from the starter baseline to the final submission — including every problem encountered, why each approach was chosen, and what it actually produced.

---

## Starting Point: Starter GBT Baseline

**grade.py MAE: ~351 s**

The starter `baseline.py` trains a gradient-boosted tree (XGBoost) on 6 raw features: `pickup_zone`, `dropoff_zone`, `hour_of_day`, `day_of_week`, `month`, `passenger_count`. It uses the default XGBoost settings, trains on a small sample of data, and makes a single prediction per request.

The README itself points out the first thing worth noticing: this "baseline" actually performs *worse* than a dead-simple 10-line zone-pair lookup (300 s vs 351 s). That was the first signal that the features mattered far more than the model class.

---

## Approach 1 — Zone-Pair Lookup Table

**grade.py MAE: 304.5 s | Improvement: −46.5 s vs baseline**

**Idea:** Before training anything, compute the mean trip duration for every (pickup\_zone, dropoff\_zone) pair directly from historical data. For an unseen pair, fall back to the global mean.

**Why it works:** The zone-pair mean already captures the strongest signal in the data — where you start and where you end determines most of the trip time. No ML needed.

**What we learned:** The starter GBT baseline was ignoring the single most powerful feature: the zone-pair average. Every approach after this used zone-pair statistics as the core feature.

---

## Approach 2 — XGBoost + 13 Engineered Features

**grade.py MAE: 292.4 s | Improvement: −12.1 s vs Approach 1**

**Idea:** Train XGBoost but give it substantially better features — layer in zone-pair statistics (mean, median, percentiles, count) on top of the temporal and zone features.

**New features added:**
- `zone_pair_avg`, `zone_pair_median`, `zone_pair_p25`, `zone_pair_p75`, `zone_pair_count`
- `is_rush_hour` (Mon–Fri 7–9am and 4–7pm)
- `is_weekend`, `is_night`
- `is_holiday` (NYC public holidays)
- `hour_x_dow` (interaction term: hour × day-of-week, captures "Tuesday 8am" vs "Saturday 8am" patterns)

**Key insight:** The zone-pair count feature lets the model discount routes with few historical samples, falling back gracefully to priors rather than overfitting to sparse pairs.

---

## Approach 3 — LightGBM + 23 Features + Spatial Coordinates

**grade.py MAE: 289.2 s | Improvement: −3.2 s vs Approach 2**

**Idea:** Switch from XGBoost to LightGBM (faster, handles categoricals better) and add spatial coordinate features from the NYC taxi zone shapefile.

**New features added (vs Approach 2):**
- `haversine_km` — straight-line crow-flies distance between zone centroids (strong proxy for trip length)
- `pickup_lat`, `pickup_lon`, `dropoff_lat`, `dropoff_lon` — absolute coordinates, lets the model learn spatial gradients (Midtown vs outer boroughs)
- `pickup_zone_avg`, `dropoff_zone_avg` — marginal averages for each individual zone regardless of pairing

**Why haversine matters:** Two different zone pairs with identical zone-pair statistics could have very different times if one is a short hop and the other is a long cross-borough trip. Haversine distance breaks that tie.

**How we got the coordinates:** Downloaded the official NYC taxi zone shapefile, computed centroids in the projected CRS (EPSG:2263 — NY State Plane, accurate for distance), then re-projected to lat/lon (EPSG:4326). All 263 zones precomputed and stored in the bundle.

---

## Approach 4 — Stacked Model (LightGBM → LightGBM)

**grade.py MAE: 288.3 s | Improvement: −0.9 s vs Approach 3**

**Idea:** Use stacking — train a first-level LightGBM, use its predictions as an additional feature in a second-level LightGBM. The second model learns to correct systematic errors in the first.

**Problem:** The gain was tiny (0.9 s). Stacking requires out-of-fold predictions to avoid data leakage, which is expensive, and the second model mostly just memorized the first model's predictions rather than fixing real errors. The feature engineering ceiling had been hit for tabular tree models.

**Conclusion:** To go further, we needed a fundamentally different model class — one capable of learning dense continuous representations that tree splits cannot express. That pointed to deep learning.

---

## Approach 5 — Neural Network with Zone Embeddings (CPU)

**grade.py MAE: 279.8 s | Improvement: −8.5 s vs Approach 4**

**Architecture — EtaNet:**
- **Zone embeddings:** Each of 265 zones gets a learned 32-dimensional embedding vector. Pickup zone and dropoff zone embeddings are concatenated (64 dims). These are trained end-to-end.
- **MLP:** Embedding concat (64) + dense features (21) → Linear(85→256) → BatchNorm → ReLU → Linear(256→128) → BN → ReLU → Linear(128→64) → BN → ReLU → Linear(64→1)
- **Training:** 20 epochs, batch=65536, Adam + OneCycleLR scheduler, MSE loss, CPU only

**Why zone embeddings beat one-hot encoding:** With 265 zones, a one-hot encoding gives 530 binary features that treat every zone as completely independent. Embeddings let the model discover that "zone 161 (Midtown Center) and zone 162 (Midtown East) share similar traffic patterns" by learning similar embedding vectors — a form of automatic zone clustering.

**Key issue (later resolved):** Training on CPU meant training on only 10M rows with 20 epochs took ~2 hours. The model was clearly underfitting — more data and more epochs would help, but CPU was the bottleneck.

---

## Approach 6 — GPU-Trained NN + LightGBM Ensemble

**grade.py MAE: 271.5 s | Improvement: −8.3 s vs Approach 5**

**What changed:**
1. **GPU training** — moved from CPU to CUDA (NVIDIA GTX 1650, 4GB VRAM)
2. **More data** — 20M training rows (vs 10M)
3. **More epochs** — 30 epochs (vs 20)
4. **Larger batch** — 131,072 (vs 65,536) — better GPU utilization
5. **Ensemble** — also trains LightGBM (1,000 trees) and blends: `0.6 × NN + 0.4 × LGB`

**Ensemble result:** NN alone: 269.5 s. LightGBM alone: 283.0 s. Blend (0.6/0.4): 274.2 s. NN alone actually *beats* the blend — LightGBM was pulling the ensemble up. Set `_NN_WEIGHT = 1.0` in `predict.py`.

### Problems Encountered in Approach 6

**Problem 1: GPU not used — `torch.cuda.is_available()` returned False**

The virtual environment had been created with `torch==2.5.1+cpu` (the default pip wheel, CPU-only). CUDA was available on the system but PyTorch was not compiled for it.

Fix: reinstall PyTorch from the CUDA-specific wheel index:
```
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
```
The `--no-cache-dir` was required because pip's local cache contained corrupt fragments from a partial previous download, causing a `MemoryError` on decompression.

**Problem 2: Out-of-Memory loading 37M rows**

`pd.read_parquet()` materializes the entire table into RAM before returning — 37M rows × ~20 columns ≈ 4+ GB contiguous allocation. With 8GB total system RAM this caused a `MemoryError`.

**Attempts that failed:**
- Row-group dict concat: row groups for train.parquet are large (~900k rows) but PyArrow still allocates the full RecordBatch before converting to pandas
- `pq.concat_tables()`: wrong module — that lives in `pyarrow`, not `pyarrow.parquet`

**Final solution:** `ParquetFile.iter_batches(batch_size=500_000)` — PyArrow streams 500k rows at a time. For each batch we apply probabilistic sampling (`random() < sample_rate`) before converting to pandas. This keeps RAM usage flat regardless of dataset size.

```python
sample_rate = TRAIN_ROWS * 1.5 / total_rows
batches = []
for batch in pf.iter_batches(batch_size=500_000):
    if random.random() < sample_rate:
        batches.append(batch.to_pandas())
train = pd.concat(batches).sample(n=TRAIN_ROWS)
```

**Problem 3: Model loading failure after GPU fix**

After reinstalling GPU PyTorch, the old `model.pkl` from Approach 5 was still on disk. `predict.py` tried `_BUNDLE["lgb_features"]` — but Approach 5 bundles didn't have that key. Fixed by using `.get()` for all optional bundle keys.

---

## Approach 7 — Weather Features (Open-Meteo NYC Hourly)

**grade.py MAE: 271.1 s | Improvement: −0.4 s vs Approach 6**

**Motivation:** The README mentions weather as an unused dataset signal. NYC taxi trip times are affected by rain and snow (slower speeds, more traffic), extreme cold (more pickups, less walking), and visibility. The eval set is a winter-holiday slice where weather variance is high.

**Data source:** Open-Meteo free historical weather API (`archive-api.open-meteo.com`) — no API key required, no cost, legal to use. Downloaded 2023 hourly NYC weather: 9,504 rows × 6 columns.

**Columns:** `temp_c`, `precip_mm`, `wind_kph`, `visibility_km`, `weathercode` (WMO standard codes)

**Derived features:**
- `is_rain`: WMO codes 51–67, 80–82 (drizzle, rain, rain showers)
- `is_snow`: WMO codes 71–77, 85–86 (snow, snow showers)

**Two-tier weather lookup:**
- **Training:** exact hourly timestamp match (`ts.dt.floor("h")` → lookup)
- **Inference:** `climate_weather` — averages by `(month, hour_of_day)` across all 2023 data, stored in the model bundle. This gives a probabilistic "typical January 8am weather" without any external API call at inference time (required by the submission rules).

**Feature count changes:**
- Dense features (NN input): 21 → 27
- LightGBM features: 23 → 29
- MLP input dimension: 85 → 91 (64 embedding dims + 27 dense)

### Problem Encountered in Approach 7

**Out-of-memory building the weather array**

The original implementation built the weather array as:
```python
weather_vals = np.array(
    [hourly_weather.get(t, ...) for t, m, h in zip(...)],
    dtype="float32"
)  # shape (20_000_000, 6)
```
Python first builds a list of 20M 6-element Python lists (≈ 458 MB of Python objects), *then* converts the whole thing to a NumPy array — the peak allocation hits twice the final size.

Fix: build 6 separate 1D arrays, one per feature:
```python
_wlookup = [hourly_weather.get(t, ...) for t, m, h in zip(...)]
temp_c    = np.array([w[0] for w in _wlookup], dtype="float32")
precip_mm = np.array([w[1] for w in _wlookup], dtype="float32")
# ... etc
del _wlookup
```
Same data, 6× lower peak allocation. Training completed successfully.

**Why the gain was small (0.4 s):** The dev set is Dec 18–31 2023 — a 2-week winter window with relatively stable cold-but-dry weather. Weather features add the most value when there is high weather variance across the evaluation period. The held-out eval set is a 2024 winter-holiday slice where this variance is likely higher; the improvement there may exceed what the dev set shows.

---

## Summary Table

| Approach | Description | grade.py MAE | vs Previous | Cumulative |
|---|---|---|---|---|
| Starter | XGBoost, 6 raw features | ~351 s | — | — |
| 1 | Zone-pair lookup table | 304.5 s | −46.5 s | −46.5 s |
| 2 | XGBoost + 13 engineered features | 292.4 s | −12.1 s | −58.6 s |
| 3 | LightGBM + 23 features + spatial coords | 289.2 s | −3.2 s | −61.8 s |
| 4 | Stacked LightGBM | 288.3 s | −0.9 s | −62.7 s |
| 5 | EtaNet (zone embeddings + MLP, CPU) | 279.8 s | −8.5 s | −71.2 s |
| 6 | GPU NN + 20M rows + 30 epochs | 271.5 s | −8.3 s | −79.5 s |
| 7 | Weather features (Open-Meteo) | 271.1 s | −0.4 s | −79.9 s |

---

## Architecture Summary (Final Submission)

```
Input: {pickup_zone, dropoff_zone, requested_at, passenger_count}

         pickup_zone ──► Embedding(266, 32) ─┐
        dropoff_zone ──► Embedding(266, 32) ─┤── concat(64)
                                              │
    27 dense features ────────────────────────┘── concat(91)
                                                       │
                                            Linear(91 → 256)
                                            BatchNorm + ReLU
                                            Linear(256 → 128)
                                            BatchNorm + ReLU
                                            Linear(128 → 64)
                                            BatchNorm + ReLU
                                            Linear(64 → 1)
                                                       │
                                              predicted seconds
```

**27 dense features:**
- Temporal: hour, day-of-week, month
- Passenger count
- Derived temporal: is\_rush\_hour, is\_weekend, is\_night, is\_holiday, hour×dow
- Zone-pair statistics: mean, median, count, p25, p75
- Zone marginals: pickup\_zone\_avg, dropoff\_zone\_avg
- Spatial: haversine\_km, pickup\_lat, pickup\_lon, dropoff\_lat, dropoff\_lon
- Weather: temp\_c, precip\_mm, wind\_kph, visibility\_km, is\_rain, is\_snow

**Training:**
- 20M rows sampled from 37M (pyarrow iter\_batches, 500k/batch, probabilistic sampling)
- 30 epochs, batch=131,072, Adam + OneCycleLR
- Device: CUDA (NVIDIA GTX 1650 4GB VRAM)
- MSE loss, predictions clipped to [60, 7200]

**Inference:**
- Pure NumPy forward pass (no PyTorch at inference — loaded weights applied manually)
- Zone-pair stats, haversine distances, zone centroids all precomputed and stored in bundle
- Weather: `(month, hour)` climate average from bundle — no external calls
- Latency: well under 200 ms per request

---

## Next Steps: If We Continued Working on This

Everything below is concrete, ordered by expected impact, and implementable without changing the submission interface.

---

### Step 8 — Train on Full 37M Rows (Immediate, Low Effort, Clear Gain)

**Expected improvement: ~2–4 s**

We are currently training on 20M of 37M available rows because local RAM (8GB) cannot hold the full dataset in memory at once. The sampling is already OOM-safe via `pyarrow iter_batches`, but on a machine with more RAM (Google Colab has 12–51GB depending on tier, Kaggle has 13GB) we can simply set `TRAIN_ROWS = None` and use every row.

More training data:
- Improves zone embedding quality for rare zones (zones 200+ have few trips; more data gives them better-fit vectors)
- Reduces overfitting on sparse zone pairs (pairs with <10 historical trips currently get the global mean fallback)
- Lets the LightGBM ensemble actually contribute — it was pulling the ensemble up on 20M rows, but with more data its trees would have seen enough rare pairs to compete

**How:** Upload `baseline.py`, `predict.py`, and the data to Colab, set `TRAIN_ROWS = None`, run, download `model.pkl`.

---

### Step 9 — Road Network Distance Instead of Haversine

**Expected improvement: ~3–6 s**

The current `haversine_km` feature is the straight-line crow-flies distance between zone centroids. Two zone pairs can have the same haversine distance but wildly different trip times if one crosses a bridge (limited chokepoints) or follows the highway grid. For example, zone 80 (East Village) to zone 132 (JFK Airport) looks much shorter than it drives because of the Van Wyck Expressway.

**Implementation plan:**
1. Download the NYC OpenStreetMap road network using `osmnx` (a Python library)
2. For each of the ~69,000 zone-pair combinations (263 × 263), compute the shortest road-network path distance using Dijkstra
3. Store the result as a precomputed `road_km` lookup — same structure as the existing `haversine_lookup` dict
4. Replace or augment `haversine_km` with `road_km` in both `DENSE_FEATURES` and `LGB_FEATURES`
5. Save the lookup in the model bundle (adds ~5–10 MB to `model.pkl`)

This is a one-time offline computation that takes ~30–60 min to run but adds zero inference latency.

---

### Step 10 — Time-of-Day Zone Embeddings (Approach 8 Proper)

**Expected improvement: ~4–8 s**

The current EtaNet learns one 32-dimensional vector per zone. But zone 161 (Midtown Center) at 8am Friday behaves completely differently from zone 161 at 3am Saturday — different traffic, different density, different trip patterns. A single vector cannot represent both.

**Implementation plan:**

Option A — **Time-bucketed embeddings:**
Divide the week into 42 buckets (6 time periods × 7 days). Each zone gets one embedding per bucket. The embedding lookup becomes `Embedding(266 × 42, 16)` indexed by `zone_id * 42 + time_bucket`. At 16 dims (reduced from 32 to control parameter count), this is 266 × 42 × 16 = ~178k parameters vs the current 266 × 2 × 32 = 17k. Still fast at inference, no extra latency.

Option B — **Contextual embedding via attention:**
Keep 32-dim zone embeddings but concatenate a learned 8-dim "time embedding" (hour of day, day of week jointly encoded) before passing to the MLP. The model learns to condition zone representations on time without fully decoupling them.

Option B is lower risk (fewer parameters, same architecture shape) and easier to tune.

---

### Step 11 — Gradient-Boosted Trees on NN Residuals

**Expected improvement: ~2–4 s**

Instead of blending NN and LGB predictions directly (which did not help because LGB was weaker), use LightGBM to model the *errors* the NN makes.

**Implementation plan:**
1. Run the trained EtaNet on all training rows to get `nn_pred`
2. Compute residuals: `residual = actual_duration - nn_pred`
3. Train LightGBM to predict `residual` using all 29 features
4. Final prediction: `nn_pred + lgb_correction`

The NN makes systematic errors on:
- Very short trips (NN undershoots, tree can correct)
- Airport trips (fixed cost: waiting queues that the time-of-day features do not capture)
- Holidays (sparse training coverage, tree can apply a calibration offset)

LightGBM on residuals is much easier to train than LightGBM on raw durations — residuals are zero-mean and lower-variance, so fewer trees are needed.

---

### Step 12 — Quantile Loss + Uncertainty-Aware Training

**Expected improvement: ~1–3 s on MAE (indirect)**

Currently the NN uses MSE loss, which penalises large errors quadratically and pulls the model toward the conditional *mean*. MAE (what we are scored on) penalises all errors equally and pulls toward the conditional *median*. For heavy-tailed trip duration distributions (e.g. JFK pickups on a holiday), the median is a meaningfully better point estimate than the mean.

**Implementation plan:**
Replace MSE with Huber loss (smooth approximation of MAE, robust to outliers) or directly use `PinballLoss(quantile=0.5)` (which is equivalent to MAE):
```python
# Current
loss = F.mse_loss(pred, target)

# Better for MAE scoring
loss = F.huber_loss(pred, target, delta=100.0)  # delta = 100s
```
No architecture changes. Just swap the loss function and retune `delta`.

---

### Step 13 — Transformer / Attention Model (Approach 9 — Major Uplift)

**Expected improvement: ~8–15 s (speculative)**

The strongest tabular deep learning models today use attention over feature interactions rather than a fixed MLP. The model learns *which* features matter for *which* zone pairs at *which* times, rather than treating all feature interactions equally.

**Architecture: TabTransformer or FT-Transformer**

```
Each feature → learned token embedding (d_model=64)
       │
  Multi-head self-attention × 4 layers
  (model learns: "for airport trips, haversine matters more than hour;
                  for Midtown short hops, hour matters more than distance")
       │
  MLP head → predicted seconds
```

Libraries: `pytorch-tabular` (high-level) or implement with raw `nn.TransformerEncoder`.

**Why this is speculative on MAE:** Transformers require more data to outperform MLPs (≥10M rows, which we have), more compute to train (longer epochs on GPU), and more careful hyperparameter tuning. The gain could be 8–15 s or could be zero if underfitted. This is an Approach 9 experiment, not a guaranteed improvement.

---

### Step 14 — Post-Training Calibration

**Expected improvement: ~1–2 s, near-zero effort**

Even a well-trained model can have systematic bias on certain slice types. A simple isotonic regression or Platt scaling layer trained on the dev set (using out-of-fold predictions to avoid leakage) can remove these biases.

```python
from sklearn.isotonic import IsotonicRegression
calibrator = IsotonicRegression(out_of_bounds="clip")
calibrator.fit(nn_dev_preds, dev_actuals)
# At inference: final_pred = calibrator.predict([nn_raw_pred])[0]
```

This is cheap (trains in seconds), reversible, and saved in the bundle. Downside: overfits to dev distribution — skip if dev and eval distributions differ significantly.

---

### Priority Order

| Priority | Step | Effort | Expected MAE Gain |
|---|---|---|---|
| 1 | Full 37M row training (Step 8) | Low (1hr Colab) | −2–4 s |
| 2 | Road network distance (Step 9) | Medium (osmnx precompute) | −3–6 s |
| 3 | Residual LightGBM (Step 11) | Low (add to baseline.py) | −2–4 s |
| 4 | Huber/MAE loss (Step 12) | Very low (1 line change) | −1–3 s |
| 5 | Time-bucketed embeddings (Step 10) | Medium | −4–8 s |
| 6 | Calibration (Step 14) | Very low | −1–2 s |
| 7 | Transformer model (Step 13) | High | −8–15 s (speculative) |

Starting from the current 271.1 s baseline, executing Steps 8–12 (realistic, no speculative architectures) could plausibly reach **~255–260 s**. Adding the transformer (Step 13) could push below **~250 s** if it trains well on the full dataset.
