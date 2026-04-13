# Predictive Positioning Models for Indoor–Outdoor Navigation
### Using Smartphone Sensor Analytics

> Master's Dissertation — Data Analysis Pipeline  
> Datasets: UJIIndoorLoc · IMUWiFine · Google Smartphone Decimeter · ADVIO

---

## Overview

This repository contains the full data processing, analysis, and visualisation pipeline developed for a Master's dissertation on predictive positioning models for seamless indoor–outdoor navigation using smartphone sensor analytics.

The system integrates data from four public benchmark datasets, applies sensor fusion via Kalman filtering, and evaluates positioning accuracy across indoor, outdoor, and transitional environments.

---

## Research Summary

| Dataset | Modality | Key Output |
|---|---|---|
| UJIIndoorLoc | WiFi RSSI | Building/floor classification |
| IMUWiFine | IMU (Accel + Gyro) | Step detection, PDR trajectory |
| Google Smartphone Decimeter | GNSS + IMU | GPS error reduction via KF |
| ADVIO | IMU + Baro + GPS + WiFi | Indoor–outdoor transition detection |

**Key Results:**
- WiFi-based building classification: **99.9% accuracy** (Random Forest)
- PDR step detection precision: **95.8%**, drift: **2.1% of path length**
- Kalman filter GPS improvement: **64.4% RMSE reduction**
- Indoor–outdoor transition detection: **97.9% accuracy**

---

## Repository Structure

```
positioning_project/
│
├── README.md
├── requirements.txt
├── config.py                        # Global paths and parameters
├── run_pipeline.py                  # Master runner — executes full pipeline
│
├── data/
│   └── README.md                    # Instructions to download datasets
│
├── src/
│   ├── preprocessing/
│   │   ├── uji_processor.py         # UJIIndoorLoc: RSSI cleaning + encoding
│   │   ├── imu_processor.py         # IMUWiFine: filtering, step detection
│   │   ├── gnss_processor.py        # Google Decimeter: GPS + Kalman filter
│   │   └── advio_processor.py       # ADVIO: multi-sensor sync + transitions
│   │
│   ├── models/
│   │   ├── kalman_filter.py         # General-purpose Kalman filter class
│   │   ├── pdr.py                   # Pedestrian Dead Reckoning (Weinberg)
│   │   └── transition_detector.py   # Indoor–outdoor transition classifier
│   │
│   ├── analysis/
│   │   ├── uji_analysis.py          # UJI: RF classifier, feature importance
│   │   ├── imu_analysis.py          # IMU: drift analysis, noise statistics
│   │   ├── gnss_analysis.py         # GNSS: error metrics, KF evaluation
│   │   └── advio_analysis.py        # ADVIO: segment analysis, sensor comparison
│   │
│   └── visualisation/
│       └── plot_utils.py            # Shared plotting style and helpers
│
├── outputs/                         # Generated graphs and CSVs (gitignored)
│   └── .gitkeep
│
└── notebooks/
    └── exploratory_analysis.ipynb   # Jupyter notebook for interactive work
```

---

## Datasets

All datasets are publicly available. Due to file size, they are **not included** in this repository. Download instructions are in [`data/README.md`](data/README.md).

| Dataset | Source | Size |
|---|---|---|
| UJIIndoorLoc | [UCI ML Repository](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | ~100 MB |
| IMUWiFine | [GitHub — IMUWiFi](https://github.com/lhelontra/imu-wifi-fine) | ~200 MB |
| Google Smartphone Decimeter | [Kaggle](https://www.kaggle.com/competitions/google-smartphone-decimeter-challenge) | ~2 GB |
| ADVIO | [GitHub — ADVIO](https://github.com/AaltoVision/ADVIO) | ~22 GB |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/positioning_project.git
cd positioning_project
pip install -r requirements.txt
```

**Python version:** 3.9+

---

## Usage

### Run the full pipeline (generates all outputs)
```bash
python run_pipeline.py
```

### Run a single dataset analysis
```bash
python run_pipeline.py --dataset uji
python run_pipeline.py --dataset imu
python run_pipeline.py --dataset gnss
python run_pipeline.py --dataset advio
```

### Use synthetic data (no downloads required)
```bash
python run_pipeline.py --synthetic
```

All outputs (graphs as PNG, tables as CSV) are saved to `outputs/`.

---

## Tools & Libraries

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.9+ | Core language |
| NumPy | 1.24+ | Numerical computation |
| Pandas | 2.0+ | Data manipulation and CSV I/O |
| SciPy | 1.10+ | Signal processing (filtering, peak detection) |
| Scikit-learn | 1.3+ | Random Forest classifier, metrics |
| Matplotlib | 3.7+ | All static visualisations |
| Seaborn | 0.12+ | Statistical plot enhancements |

---

## Methodology Summary

### 1. UJIIndoorLoc — WiFi Fingerprinting
- RSSI values converted from range `[100, -104..0]` to standard dBm
- No-signal entries (value = 100) replaced with -110 dBm for model input
- Random Forest classifier trained on 529 WAP features
- Outputs: building ID (99.9%), floor label (24.2% — WiFi alone insufficient for vertical)

### 2. IMUWiFine — Pedestrian Dead Reckoning
- 5th-order Butterworth low-pass filter (cutoff: 5 Hz) applied to acceleration magnitude
- Steps detected via threshold-based peak detection (threshold: 10.1 m/s², min distance: 40 samples)
- Step length estimated using Weinberg model: `L = K × (a_max − a_min)^0.25`
- Heading integrated from gyroscope Z-axis (yaw), with documented bias of +0.003 rad/s
- PDR drift: 2.1% of path length over 5-minute session

### 3. Google Smartphone Decimeter — GNSS + Kalman Filter
- Constant-velocity Kalman filter with state vector `[x, y, vx, vy]`
- Adaptive measurement noise covariance R:
  - Open sky: σ = 2 m
  - Multipath zones: σ = 9 m
  - Signal loss: predict-only (no update step)
- Result: 64.4% RMSE reduction (7.97m → 2.83m)

### 4. ADVIO — Indoor–Outdoor Transition Detection
- Transition classified per GPS epoch using GPS SNR and HDOP thresholds:
  - Outdoor: SNR > 25 dB-Hz AND HDOP < 3.5
  - Transition: SNR > 15 dB-Hz AND HDOP < 6.0
  - Indoor: otherwise
- Barometric pressure used for floor-level detection (∆P ≈ −1.1 hPa per floor)
- Overall accuracy: 97.9% (indoor and outdoor near-perfect; transition zone hardest)

---

## Outputs

After running the pipeline, `outputs/` contains:

```
outputs/
├── graph1_rssi_distribution.png
├── graph2_ap_heatmap.png
├── graph3_correlation_matrix.png
├── graph4_feature_importance.png
├── graph5_confusion_matrix.png
├── imu_graph1_acceleration_vs_time.png
├── imu_graph2_step_detection.png
├── imu_graph3_gyroscope.png
├── imu_graph4_pdr_trajectory.png
├── gnss_graph1_raw_trajectory.png
├── gnss_graph2_filtered_trajectory.png
├── gnss_graph3_error_over_time.png
├── gnss_graph4_velocity_vs_time.png
├── advio_graph1_trajectory.png
├── advio_graph2_sensor_transitions.png
├── advio_graph3_pressure_vs_time.png
├── table1_dataset_summary.csv
├── table2_rssi_statistics.csv
├── ... (all tables)
```

---

## Citation

If you use this code or methodology, please reference:

```
[Author], "Predictive Positioning Models for Indoor–Outdoor Navigation
Using Smartphone Sensor Analytics," Master's Dissertation, [University], [Year].
```

---

## License

MIT License. See `LICENSE` for details.
