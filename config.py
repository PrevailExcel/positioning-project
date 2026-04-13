"""
config.py
─────────
Global configuration for the positioning analysis pipeline.
Edit paths here if your dataset locations differ.
"""

import os

# ── PATHS ──────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')

# Dataset paths (update if you have real data)
UJI_TRAIN_CSV   = os.path.join(DATA_DIR, 'UJIIndoorLoc', 'trainingData.csv')
UJI_VAL_CSV     = os.path.join(DATA_DIR, 'UJIIndoorLoc', 'validationData.csv')
IMU_DATA_DIR    = os.path.join(DATA_DIR, 'IMUWiFine')
GNSS_DATA_DIR   = os.path.join(DATA_DIR, 'google-smartphone-decimeter-challenge')
ADVIO_DATA_DIR  = os.path.join(DATA_DIR, 'ADVIO')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── SENSOR PARAMETERS ──────────────────────────────────────────
IMU_FS          = 100       # Hz — IMU sampling rate
BARO_FS         = 10        # Hz — Barometer sampling rate
GPS_FS          = 1         # Hz — GPS sampling rate
WIFI_FS         = 0.5       # Hz — WiFi scan rate

# Low-pass filter cutoff for accelerometer
LPF_CUTOFF_HZ   = 5.0
LPF_ORDER       = 4

# Step detection thresholds
STEP_THRESHOLD  = 10.1      # m/s² — minimum peak height
STEP_MIN_DIST   = 40        # samples — minimum samples between steps
STEP_PROMINENCE = 0.3       # m/s² — minimum peak prominence
STEP_K          = 0.50      # Weinberg constant for step length estimation

# ── KALMAN FILTER PARAMETERS ───────────────────────────────────
KF_PROCESS_NOISE    = 0.08  # Q diagonal (position)
KF_MEAS_NOISE_SKY   = 4.0   # R diagonal — open sky (σ ≈ 2m)
KF_MEAS_NOISE_MULTI = 81.0  # R diagonal — multipath (σ ≈ 9m)
# During signal loss: predict-only (no measurement update)

# ── TRANSITION DETECTION THRESHOLDS ────────────────────────────
OUTDOOR_SNR_THRESHOLD     = 25.0   # dB-Hz
TRANSITION_SNR_THRESHOLD  = 15.0   # dB-Hz
OUTDOOR_HDOP_THRESHOLD    = 3.5
TRANSITION_HDOP_THRESHOLD = 6.0

# ── UJIIndoorLoc ───────────────────────────────────────────────
UJI_NO_SIGNAL_VALUE  = 100      # original no-signal encoding
UJI_NO_SIGNAL_SUBST  = -110.0   # replacement dBm value for model input
UJI_N_BUILDINGS      = 3
UJI_N_WAP            = 529
RF_N_ESTIMATORS      = 120
RF_MAX_DEPTH         = 18
RF_TEST_SIZE         = 0.15
RANDOM_STATE         = 42

# ── PLOT STYLE ─────────────────────────────────────────────────
PLOT_DPI    = 150
DARK_BG     = '#0d1117'
PANEL_BG    = '#161b22'
ACCENT1     = '#58a6ff'   # blue
ACCENT2     = '#3fb950'   # green
ACCENT3     = '#f78166'   # orange/red
ACCENT4     = '#d2a8ff'   # purple
TEXT_COLOR  = '#e6edf3'
GRID_COLOR  = '#30363d'
MUTED       = '#8b949e'
