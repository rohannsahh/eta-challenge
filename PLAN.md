# ETA Challenge — Solution Plan

Current baseline Dev MAE: ~350s (XGBoost, 6 features)
Target: beat zone-pair lookup (~300s), ideally get to <250s

---

## Approach 1 — Zone-Pair Historical Averages (No ML)
**Idea:** For each (pickup_zone, dropoff_zone) pair, compute the mean duration from training data. At inference, just look it up. For unseen pairs, fall back to global mean.

**Pros:**
- Extremely simple, ~10 lines of code
- Already beats the baseline (~300s vs ~350s)
- Zero training time, instant inference
- Good sanity check / lower bound

**Cons:**
- No time-of-day awareness (8am rush ≠ 2am quiet)
- No distance awareness beyond historical averages
- Brittle for rare zone pairs (few samples = noisy average)

**Estimated Dev MAE:** ~300s
**Effort:** 30 minutes
**Status:** Not started

---

## Approach 2 — Improved XGBoost with Better Features
**Idea:** Keep XGBoost but add more powerful features on top of the 6 baseline features:
- Zone-pair average duration (from train) as a feature
- Haversine distance between zone centroids (download taxi zone shapefile)
- Rush hour flag (7-9am, 4-7pm weekdays)
- Is weekend flag
- Is NYC public holiday flag
- Hour × day_of_week interaction

**Pros:**
- Builds on existing code, minimal changes
- Zone-pair avg feature alone is very powerful
- Distance is the single most predictive raw feature for trip duration
- No new dependencies

**Cons:**
- Still limited by XGBoost's inability to generalize across zones spatially
- Need to download and process taxi zone shapefile for centroids
- Zone-pair averages must be saved into model.pkl for inference (no re-loading parquet)

**Estimated Dev MAE:** ~250-280s
**Effort:** 2-3 hours
**Status:** Not started

---

## Approach 3 — LightGBM with Full Feature Set
**Idea:** Replace XGBoost with LightGBM, which is generally faster and more accurate on tabular data. Use all features from Approach 2 plus:
- Zone-pair median (more robust than mean)
- Zone-pair percentile features (p25, p75 — captures variance)
- Pickup zone average duration (not just pair)
- Dropoff zone average duration
- Time block (morning/afternoon/evening/night) as categorical
- Month × hour interaction

**Pros:**
- LightGBM typically 20-30% faster training than XGBoost
- Better handling of categorical features natively
- More accurate on large tabular datasets
- Can train on all 37M rows comfortably

**Cons:**
- New dependency (lightgbm) — adds ~50MB to Docker image (still within 2.5GB limit)
- Slightly more complex hyperparameter tuning
- model.pkl grows slightly larger

**Estimated Dev MAE:** ~230-260s
**Effort:** 3-4 hours (after Approach 2 features are ready)
**Status:** Not started

---

## Approach 4 — Stacked Model (Zone-Pair Lookup + LightGBM)
**Idea:** Use zone-pair historical average as the primary prediction, then train a LightGBM model to predict the **residual** (error between zone-pair avg and actual). Final prediction = zone_pair_avg + residual_model_prediction.

**Pros:**
- Zone-pair avg handles the bulk of variance
- Residual model only needs to learn time-of-day / weather effects (much simpler)
- Often outperforms a single model on this type of problem
- Interpretable: "base estimate + adjustment"

**Cons:**
- Two models to maintain and serialize into model.pkl
- Residual training requires careful handling (don't use dev set to compute averages)
- Slightly more complex predict.py

**Estimated Dev MAE:** ~220-250s
**Effort:** 4-5 hours
**Status:** Not started

---

## Approach 5 — Neural Network with Zone Embeddings (GPU recommended)
**Idea:** Train a small neural network where:
- pickup_zone and dropoff_zone each get a learned 32-dim embedding
- Time features (hour, dow, month) are fed as dense inputs
- All concatenated → 3 dense layers → predict duration
- Train on full 37M rows on Kaggle/Colab GPU (~1-2 hours)

**Pros:**
- Embeddings let model learn that nearby zones behave similarly (spatial generalization)
- Can capture complex interactions automatically (e.g., JFK at 6am vs 6pm)
- Typically the strongest approach for this type of problem
- PyTorch model serializes cleanly to model.pkl

**Cons:**
- Needs GPU for practical training (Kaggle/Colab free tier ~30 GPU-hours/week)
- More complex code (data loaders, training loop, etc.)
- Larger Docker image if PyTorch is added (~1.5GB just for torch CPU)
- Inference slightly slower than tree models (still well within 200ms limit)
- Risk: more things can go wrong (gradient issues, overfitting)

**Estimated Dev MAE:** ~200-230s
**Effort:** 8-12 hours + GPU setup on Kaggle/Colab
**Status:** Not started

---

## Approach 6 — Weather Feature Join (Add-on to any above)
**Idea:** Download NOAA hourly weather data for NYC (JFK/LGA stations) for 2023. Join to training data on hour. Add features: temperature, precipitation, snow, wind speed.

**Pros:**
- Rain and snow measurably increase trip durations
- Freely available public data (NOAA API)
- ~5-10s MAE improvement on top of any model

**Cons:**
- At inference time you don't have real weather — need a proxy (e.g., month + hour as weather proxy, or historical avg weather by hour/month)
- Extra data pipeline complexity
- NOAA API can be slow / unreliable to download

**Estimated Dev MAE improvement:** ~5-15s on top of any model
**Effort:** 3-4 hours
**Status:** Not started

---

## Progress Tracker

| Step | Approach | Expected MAE | Actual Dev MAE | grade.py MAE | Status |
|------|----------|-------------|----------------|--------------|--------|
| 1 | Zone-pair lookup (no ML) | ~300s | 301.2s | 304.5s | ✅ Done |
| 2 | XGBoost + zone-pair avg + distance + time flags (13 features) | ~260s | 290.7s | 292.4s | ✅ Done |
| 3 | LightGBM + extended features (23 features) | ~240s | 287.1s | 289.2s | ✅ Done |
| 4 | Stacked model (zone-pair lookup + LightGBM residual) | ~225s | 286.3s | 288.3s | ✅ Done |
| 5 | Neural net with zone embeddings (CPU, 10M rows, 20 epochs) | ~210s | 277.7s | 279.8s | ✅ Done |
| 6 | GPU-trained NN + LightGBM ensemble (20M rows, 30 epochs, CUDA) | ~270s | 269.5s (NN) / 274.2s (ensemble) | 271.5s | ✅ Done |

**Original XGBoost baseline: ~351s → Current best: 271.5s → Total improvement: -79.5s**

---

## Hard Constraints to Keep in Mind
- Inference ≤ 200ms per request on CPU
- Docker image ≤ 2.5GB (baseline ~2.02GB, ~500MB headroom)
- No external API calls at inference time — all lookups must be in model.pkl or bundled files
- Do NOT use 2024 data anywhere in training
- All zone-pair averages / lookup tables must be serialized into model.pkl at training time

---

## Files to Modify
- `baseline.py` — training logic (replace entirely for each approach)
- `predict.py` — inference logic (must match features used in training)
- `requirements.txt` — add lightgbm when needed
- `Dockerfile` — may need libgomp update if switching to LightGBM
- `SUBMISSION_TEMPLATE.md` — fill in at the end
