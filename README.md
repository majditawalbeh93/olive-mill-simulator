# Olive Mill Digital Twin & Simulator (v3.4)

**English Version** | [النسخة العربية](README.ar.md)

An integrated platform for modeling, simulating, and operating a modern industrial olive mill using **Discrete-Event Simulation (Python SimPy)**, **Machine Learning (XGBoost)**, and live operational interfaces (**HTML/JS** and **Streamlit**).

* **Live Control Room & TV Display:** https://majditawalbeh93.github.io/olive-mill-simulator/
* **GitHub Repository & Results:** https://github.com/majditawalbeh93/olive-mill-simulator

---

## ⚙️ Engineering Architecture & Operational Model (v3.4)

The system models an industrial olive mill consisting of **4 production lines × 7 malaxers** (**28 malaxers total**, **600 kg capacity each** with strict batch integrity and no mixing between farmers). **Weight-based dynamic line scaling** automatically opens an additional line every **4,200 kg** to optimize energy usage.

### Unified 5-Stage Cold-Press Pipeline (1,800 kg/hr = 30 kg/min)

1. **Weighing & Unloading:** ~`5` min (`triangular(3, 5, 8)` in SimPy).
2. **Defoliation, Washing & Crushing:** `2 + 0.012 × weight_kg` min, with **Malaxer 1** beginning malaxation in parallel as soon as the first `600` kg are filled.
3. **Malaxation:** `45` min (cold-press industrial standard ≤ 27°C).
4. **Horizontal Decanter:** `weight_kg ÷ 30` min + **`5` min changeover** between farmers to prevent oil mixing.
5. **Vertical Separator & Filling Tail:** `(2 + 0.0015 × weight_kg) + (2 + 0.0010 × weight_kg)` min.

* Includes stochastic equipment breakdowns and mandatory **10-ton cleaning stops** (15 min downtime).

---

## ✨ Key Features

### 1. Live Control Room & TV Display (`index.html`)
* Starts completely clean (zero dummy data) with `localStorage` persistence and password-protected reset (`0000`).
* Automatic and manual progression across the 5 stages with live, weight-dependent countdown timers.
* Displays ticket codes and farmer names inside all 28 malaxers, with fault simulation and automatic load failover.
* **Add olives to existing tickets** with real **Split-Ticket** handling whenever reserved malaxer capacity is exceeded, automatically recalculating wait times for all customers.
* **Oil yield & extraction ratio (%) logging** by kilograms or tins (16 kg/tin) with `Excel/CSV` daily export.
* **Printable bank-style tickets** with QR codes, **WhatsApp** status updates, and a **TV Mode** lobby display with a built-in **Web Audio API chime**.

### 2. Bilingual Management & Analytics Platform (`app.py` — Streamlit)
* Full **Arabic (RTL)** and **English (LTR)** interface with a unified olive-and-gold visual theme.
* 4 integrated tabs: **Reception & Live Queue** (persisted to `results/live_mill_state.json`), **Mill Performance**, **What-If Simulator** (including `±15%` demand stress testing), and **Forecast Diagnostics**.
* Closed-loop integration with the trained **XGBoost** surrogate model for live wait-time and acidity risk inference.

---

## 📂 Project Structure

```text
olive-mill-simulator/
├── olive_mill_simpy.py      # SimPy DES engine & unified compute_batch_timeline()
├── run_experiments.py       # 30-replication Strict CRN runner, plots & ML dataset builder
├── train_ml_predictor.py    # XGBoost training, evaluation & metadata export
├── app.py                   # Bilingual interactive management platform (Streamlit)
├── index.html               # Live control room, TV display & ticketing UI
├── requirements.txt         # Python dependencies
├── .streamlit/config.toml   # Streamlit theme configuration
└── results/                 # Simulation outputs, plots & trained XGBoost model
```

---

## 🚀 How to Run

### 1. Live Web Interface
Open directly in any browser: https://majditawalbeh93.github.io/olive-mill-simulator/

### 2. Streamlit Platform (Local)
```bash
# Install required dependencies
python -m pip install -r requirements.txt

# Launch the app
python -m streamlit run app.py
```

### 3. Re-run Experiments & Retrain ML Model
```bash
# Run 30 replications (Seeds 300-329) with Strict CRN across all 5 policies
python run_experiments.py

# Train XGBoost (Train: Seeds 300-323 | Test: Seeds 324-329)
python train_ml_predictor.py
```

---

## 📊 Statistical Methodology & Saved Outputs

* Compares 5 scheduling policies (`FIFO`, `SPT`, `APPOINTMENTS`, `HYBRID`, `SMART_QUALITY`) across **30 independent replications using Strict CRN** (identical farmer counts, weights, harvest ages, containers, and breakdown rolls per seed; only arrival timing differs).
* Computes **time-weighted average active lines** ($\frac{1}{T}\int_0^T n(t)\,dt$).
* Automatically saves all updated tables and figures inside `results/` (`summary_comparison.csv`, `sensitivity_analysis.csv`, `ml_policy_comparison.csv`, `run_metadata.json`, `ml_metadata.json`, `scenario_comparison_30runs.png`, `ml_surrogate_evaluation.png`).