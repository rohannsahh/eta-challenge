# Submission Writeup

---

## Final score

Dev MAE: **271.1 s**
(vs ~351 s starter GBT baseline — improvement of ~80 s)

---

## Approach, in one paragraph

The final model is **EtaNet**, a PyTorch neural network with learned zone embeddings, trained on 20M NYC taxi trips using a CUDA GPU. Each of the 265 pickup and dropoff zones gets a 32-dimensional learned embedding vector; these are concatenated and fed into a 3-layer MLP alongside 27 engineered dense features (temporal flags, zone-pair historical statistics, haversine distance between zone centroids, spatial coordinates, and 6 NYC hourly weather features from Open-Meteo). The model is trained for 30 epochs with Adam + OneCycleLR. A LightGBM model (1,000 trees, 29 features) is trained alongside the NN but disabled in the final submission because NN alone outperforms the blend. Inference runs as a pure NumPy forward pass — no PyTorch dependency at runtime.

---

## What didn't work

**Stacking (Approach 4):** Trained a second LightGBM on the first's predictions. Gain was 0.9 s — barely above noise. Stacking on tabular data requires perfect out-of-fold predictions to avoid leakage, and the second model mostly memorised the first rather than learning to correct its errors.

**LightGBM in the ensemble:** LightGBM dev MAE was 283 s vs NN's 269.5 s. Blending at 0.6/0.4 produced 274 s — *worse* than NN alone. Set `_NN_WEIGHT = 1.0` and ignored the LGB prediction at inference.

**Allocating a (20M, 6) intermediate array for weather features:** `np.array([6-element list for each row])` caused Python to build 20M Python list objects before converting — 458 MB peak allocation that OOM'd on 8GB RAM. Fixed by building 6 separate 1D arrays instead.

---

## Where AI tooling sped things up most

GitHub Copilot (Claude Sonnet backend) was used throughout via VS Code agent mode. The biggest speedups:

- **OOM debugging:** The pyarrow memory issue (37M rows crashing with 4GB malloc) required three different approaches before the `iter_batches` streaming solution worked. Copilot identified the root cause (PyArrow materialises the full table) and produced the exact sampling loop immediately.
- **GPU fix:** Diagnosing that the venv had `torch+cpu` instead of `torch+cu121` and producing the exact pip install command with `--no-cache-dir` (needed because a corrupt cache caused a secondary MemoryError) took seconds instead of an hour of searching.
- **Feature engineering pipeline:** The zone centroid + haversine precompute loop, the weather lookup + climate fallback design, and the pre-allocated `dense` array pattern were all produced directly without iteration.

Where it fell short: it can't run the model and observe actual training loss curves, so hyperparameter tuning (EPOCHS, HIDDEN dims, LR) required manual trial-and-error.

---

## Next experiments

1. **Full 37M row training** on Colab/Kaggle GPU (currently using 20M) — expected ~2–4 s gain
2. **Road network distance** via osmnx: replace haversine with actual drive distance for all 69k zone pairs — expected ~3–6 s
3. **LightGBM on NN residuals** instead of blending predictions — tree models are better at correcting systematic NN errors on rare pairs
4. **Huber loss** instead of MSE — scored on MAE, so training on MAE-equivalent loss should improve calibration on long-tail trips

---

## How to reproduce

```bash
git clone https://github.com/rohannsahh/eta-challenge.git
cd eta-challenge

python -m venv .venv
source .venv/bin/activate          # Windows: . .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121  # GPU
# or: pip install torch  (CPU-only, slower training)

python data/download_data.py       # ~500 MB, one-time
python data/download_weather.py    # ~1 MB, one-time

python baseline.py                 # ~40 min on GTX 1650; writes model.pkl
python grade.py                    # prints Dev MAE
```

---

*Total time spent: ~8 hours.*
