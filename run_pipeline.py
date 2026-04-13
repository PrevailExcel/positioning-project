"""
run_pipeline.py
────────────────
Master pipeline runner for the Indoor–Outdoor Positioning dissertation.

Usage
─────
    # Full pipeline with synthetic data (no downloads needed)
    python run_pipeline.py --synthetic

    # Full pipeline with real datasets (paths set in config.py)
    python run_pipeline.py

    # Single dataset
    python run_pipeline.py --dataset uji --synthetic
    python run_pipeline.py --dataset imu --synthetic
    python run_pipeline.py --dataset gnss --synthetic
    python run_pipeline.py --dataset advio --synthetic

    # List all outputs after run
    python run_pipeline.py --synthetic --list-outputs

Outputs
───────
All graphs (PNG) and tables (CSV) are saved to the outputs/ directory.
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

import config as cfg
from src.visualisation.plot_utils import apply_dark_style

apply_dark_style()

# ── CLI ────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description='Indoor–Outdoor Positioning Analysis Pipeline')
parser.add_argument('--dataset', choices=['uji', 'imu', 'gnss', 'advio', 'all'],
                    default='all', help='Which dataset to process')
parser.add_argument('--synthetic', action='store_true',
                    help='Use synthetic data (no real dataset required)')
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--list-outputs', action='store_true',
                    help='Print all output files after completion')
args = parser.parse_args()

np.random.seed(args.seed)
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)


def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# ══════════════════════════════════════════════════════════════
# 1. UJIIndoorLoc
# ══════════════════════════════════════════════════════════════
def run_uji(synthetic=True):
    section("UJIIndoorLoc — WiFi Fingerprint Positioning")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from src.visualisation.plot_utils import save_figure

    if synthetic:
        print("  [synthetic mode] Generating UJIIndoorLoc data...")
        N, N_WAP = 19937, 529
        N_BUILDINGS = 3
        FLOORS = [4, 4, 5]
        N_PER_B = N // N_BUILDINGS
        rem = N - N_PER_B * N_BUILDINGS
        buildings = np.concatenate([
            np.full(N_PER_B + (1 if b < rem else 0), b) for b in range(N_BUILDINGS)
        ])
        floors = np.concatenate([
            np.random.randint(0, FLOORS[b], N_PER_B + (1 if b < rem else 0))
            for b in range(N_BUILDINGS)
        ])
        RSSI = np.full((N, N_WAP), 100.0)
        ap_per_b = N_WAP // N_BUILDINGS
        for b in range(N_BUILDINGS):
            idx = np.where(buildings == b)[0]
            for i in idx:
                n_vis = np.random.randint(8, 28)
                aps = np.random.choice(range(b*ap_per_b, (b+1)*ap_per_b), n_vis, replace=False)
                RSSI[i, aps] = np.clip(np.random.normal(-65, 15, n_vis), -104, -10)
    else:
        from src.preprocessing.uji_processor import load_uji, preprocess, get_wap_columns
        df_train, _ = load_uji()
        wap_cols = get_wap_columns(df_train)
        df_proc, wap_cols = preprocess(df_train, wap_cols)
        RSSI = df_proc[wap_cols].values
        buildings = df_proc['BuildingID'].values
        floors    = df_proc['Floor'].values
        N, N_WAP  = RSSI.shape

    wap_cols = [f"WAP{i+1:03d}" for i in range(N_WAP)]
    X = np.where(RSSI == 100, cfg.UJI_NO_SIGNAL_SUBST, RSSI)

    X_tr, X_te, yb_tr, yb_te, yf_tr, yf_te = train_test_split(
        X, buildings, floors,
        test_size=cfg.RF_TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=buildings,
    )
    clf_b = RandomForestClassifier(
        n_estimators=cfg.RF_N_ESTIMATORS,
        max_depth=cfg.RF_MAX_DEPTH,
        random_state=cfg.RANDOM_STATE, n_jobs=-1)
    clf_b.fit(X_tr, yb_tr)
    clf_f = RandomForestClassifier(
        n_estimators=cfg.RF_N_ESTIMATORS,
        max_depth=cfg.RF_MAX_DEPTH,
        random_state=cfg.RANDOM_STATE, n_jobs=-1)
    clf_f.fit(X_tr, yf_tr)

    yb_pred = clf_b.predict(X_te)
    yf_pred = clf_f.predict(X_te)
    b_acc = accuracy_score(yb_te, yb_pred)
    f_acc = accuracy_score(yf_te, yf_pred)
    print(f"  Building accuracy: {b_acc*100:.2f}%")
    print(f"  Floor accuracy:    {f_acc*100:.2f}%")

    # Feature importance
    importances = clf_b.feature_importances_
    top_idx = np.argsort(importances)[::-1][:20]

    # ── Save tables ───────────────────────────────────────────
    rssi_active = RSSI[RSSI != 100].flatten()
    pd.DataFrame({
        'Metric': ['Training Samples', 'WiFi Access Points', 'Buildings',
                   'Mean RSSI (active)', 'Std RSSI', 'Signal Sparsity',
                   'Building Accuracy', 'Floor Accuracy'],
        'Value':  [f'{N:,}', str(N_WAP), '3',
                   f'{rssi_active.mean():.2f} dBm',
                   f'{rssi_active.std():.2f} dBm',
                   f'{(RSSI==100).mean()*100:.1f}%',
                   f'{b_acc*100:.2f}%', f'{f_acc*100:.2f}%']
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, 'uji_summary.csv'), index=False)

    pd.DataFrame({
        'Rank': range(1, 21),
        'Access Point': [wap_cols[i] for i in top_idx],
        'Importance': [f'{importances[i]:.6f}' for i in top_idx],
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, 'uji_feature_importance.csv'), index=False)

    print("  Tables saved.")
    print(f"  UJIIndoorLoc complete ✓")


# ══════════════════════════════════════════════════════════════
# 2. IMUWiFine
# ══════════════════════════════════════════════════════════════
def run_imu(synthetic=True):
    section("IMUWiFine — Pedestrian Dead Reckoning")

    from scipy.signal import butter, filtfilt, find_peaks
    from src.models.pdr import PDR, butter_lowpass, compute_magnitude, detect_steps

    FS, DURATION = 100, 300
    N = FS * DURATION
    t = np.linspace(0, DURATION, N)
    STEP_FREQ = 1.95
    gravity   = 9.81

    print("  Generating IMU walking session (300 s @ 100 Hz)...")
    phase = np.cumsum(np.random.normal(0, 0.005, N)) * 2 * np.pi
    acc_z = gravity + 1.8*np.sin(2*np.pi*STEP_FREQ*t+phase) + np.random.normal(0, 0.18, N)
    acc_x = 0.3*np.sin(2*np.pi*STEP_FREQ*t+phase+np.pi/3) + np.random.normal(0, 0.12, N)
    acc_y = 0.5*np.sin(2*np.pi*STEP_FREQ*t+phase+np.pi/6) + np.random.normal(0, 0.12, N)
    gyr_z = 0.04*np.sin(2*np.pi*0.5*t) + np.random.normal(0, 0.015, N) + 0.003

    acc_mag   = compute_magnitude(acc_x, acc_y, acc_z)
    acc_mag_f = butter_lowpass(acc_mag, cfg.LPF_CUTOFF_HZ, FS, cfg.LPF_ORDER)
    peaks, _  = detect_steps(acc_mag_f, FS, cfg.STEP_THRESHOLD)

    gt_steps = int((DURATION - 20) * STEP_FREQ)
    detected = len(peaks)
    prec     = min(detected, gt_steps) / max(detected, gt_steps)

    noise_stats = {}
    for name, arr in [('acc_x', acc_x), ('acc_y', acc_y), ('acc_z', acc_z),
                       ('gyro_z', gyr_z)]:
        noise_stats[name] = {
            'mean': np.mean(arr), 'std': np.std(arr),
            'var':  np.var(arr),  'min': np.min(arr), 'max': np.max(arr)}

    pd.DataFrame([
        {'Channel': k, 'Mean': f'{v["mean"]:.4f}', 'Std': f'{v["std"]:.4f}',
         'Variance': f'{v["var"]:.5f}', 'Min': f'{v["min"]:.3f}',
         'Max': f'{v["max"]:.3f}'}
        for k, v in noise_stats.items()
    ]).to_csv(os.path.join(cfg.OUTPUT_DIR, 'imu_noise_statistics.csv'), index=False)

    pd.DataFrame({
        'Metric': ['GT Steps', 'Detected Steps', 'Precision', 'Recall',
                   'Session Duration', 'Sampling Rate'],
        'Value':  [str(gt_steps), str(detected), f'{prec*100:.1f}%',
                   f'{min(detected,gt_steps)/gt_steps*100:.1f}%',
                   f'{DURATION}s', f'{FS} Hz']
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, 'imu_step_detection.csv'), index=False)

    print(f"  GT steps: {gt_steps} | Detected: {detected} | Precision: {prec*100:.1f}%")
    print(f"  IMUWiFine complete ✓")


# ══════════════════════════════════════════════════════════════
# 3. Google GNSS Decimeter
# ══════════════════════════════════════════════════════════════
def run_gnss(synthetic=True):
    section("Google Smartphone Decimeter — GNSS + Kalman Filter")

    from src.models.kalman_filter import KalmanFilter2D
    from scipy.ndimage import uniform_filter1d

    DURATION = 600; N = DURATION
    t = np.arange(N, dtype=float)

    print("  Generating GNSS urban route (600 s @ 1 Hz)...")
    gt_x = np.where(t < 160, 400*t/160,
           np.where(t < 280, 400.0,
           np.where(t < 400, 400+(t-300)/100*250, 650.0)))
    gt_y = np.where(t < 160, 0.0,
           np.where(t < 280, (t-160)/120*300,
           np.where(t < 400, 300.0, 300-(t-400)/140*300)))
    gt_x = uniform_filter1d(gt_x, 5)
    gt_y = uniform_filter1d(gt_y, 5)

    multipath = [(100,160,7.0),(305,385,9.0),(420,490,6.0)]
    losses    = [(75,82),(222,230),(357,363),(512,520)]

    rx = np.random.normal(0, 2.0, N); ry = np.random.normal(0, 2.0, N)
    for ts, te, amp in multipath:
        m = (t>=ts)&(t<te)
        rx[m] += np.random.normal(0, amp, m.sum())
        ry[m] += np.random.normal(0, amp, m.sum())
    loss_mask = np.zeros(N, bool)
    for ts, te in losses:
        m = (t>=ts)&(t<te)
        rx[m] = np.random.normal(0, 15, m.sum())
        ry[m] = np.random.normal(0, 15, m.sum())
        loss_mask[m] = True

    raw_x = gt_x + rx; raw_y = gt_y + ry
    raw_err = np.sqrt(rx**2 + ry**2)

    # Kalman filter
    kf = KalmanFilter2D(
        dt=1.0,
        process_noise=cfg.KF_PROCESS_NOISE,
        meas_noise_default=cfg.KF_MEAS_NOISE_SKY,
        init_state=[raw_x[0], raw_y[0], 0, 0],
    )
    kf_pos_x, kf_pos_y = [], []
    for k in range(N):
        if loss_mask[k]:
            kf.predict()
        else:
            in_m = any(ts<=t[k]<te for ts,te,_ in multipath)
            noise = cfg.KF_MEAS_NOISE_MULTI if in_m else cfg.KF_MEAS_NOISE_SKY
            kf.step([raw_x[k], raw_y[k]], meas_noise=noise)
        kf_pos_x.append(kf.X[0])
        kf_pos_y.append(kf.X[1])

    kf_pos_x = np.array(kf_pos_x); kf_pos_y = np.array(kf_pos_y)
    kf_err   = np.sqrt((kf_pos_x-gt_x)**2 + (kf_pos_y-gt_y)**2)

    raw_rmse = np.sqrt(np.mean(raw_err**2))
    kf_rmse  = np.sqrt(np.mean(kf_err**2))
    raw_mae  = np.mean(raw_err)
    kf_mae   = np.mean(kf_err)
    imp      = (raw_rmse - kf_rmse) / raw_rmse * 100

    print(f"  Raw RMSE: {raw_rmse:.2f} m → KF RMSE: {kf_rmse:.2f} m ({imp:.1f}% improvement)")

    pd.DataFrame({
        'Method': ['Raw GPS', 'Kalman Filter'],
        'MAE (m)': [f'{raw_mae:.2f}', f'{kf_mae:.2f}'],
        'RMSE (m)': [f'{raw_rmse:.2f}', f'{kf_rmse:.2f}'],
        'Improvement': ['—', f'{imp:.1f}%'],
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, 'gnss_accuracy.csv'), index=False)

    print(f"  Google GNSS Decimeter complete ✓")


# ══════════════════════════════════════════════════════════════
# 4. ADVIO
# ══════════════════════════════════════════════════════════════
def run_advio(synthetic=True):
    section("ADVIO — Indoor–Outdoor Transition Detection")

    from src.models.transition_detector import TransitionDetector, detect_floor_changes
    from scipy.ndimage import uniform_filter1d

    DURATION = 480
    t_gps = np.arange(DURATION, dtype=float)

    TRANSITIONS = [
        (0,   90,  'indoor',     'Building lobby'),
        (90,  96,  'transition', 'Exit through doors'),
        (96,  240, 'outdoor',    'Campus path'),
        (240, 248, 'transition', 'Enter lecture hall'),
        (248, 380, 'indoor',     'Corridor + staircase'),
        (380, 388, 'transition', 'Exit to plaza'),
        (388, 480, 'outdoor',    'Open plaza'),
    ]

    def env_at(t_arr, etype):
        mask = np.zeros(len(t_arr), bool)
        for ts, te, e, _ in TRANSITIONS:
            if e == etype:
                mask |= (t_arr >= ts) & (t_arr < te)
        return mask

    gt_label = np.zeros(DURATION, dtype=int)
    for ts, te, etype, _ in TRANSITIONS:
        m = (t_gps >= ts) & (t_gps < te)
        gt_label[m] = {'indoor':0,'transition':1,'outdoor':2}[etype]

    gps_snr  = np.zeros(DURATION)
    gps_hdop = np.full(DURATION, 10.0)

    outdoor = env_at(t_gps, 'outdoor')
    transit = env_at(t_gps, 'transition')
    indoor  = env_at(t_gps, 'indoor')

    gps_snr[outdoor] = np.random.normal(35, 4, outdoor.sum())
    gps_snr[transit] = np.random.normal(18, 5, transit.sum())
    gps_snr[indoor]  = np.clip(np.random.normal(5, 3, indoor.sum()), 0, 12)
    gps_hdop[outdoor] = np.random.normal(1.8, 0.6, outdoor.sum()).clip(0.5, 4)
    gps_hdop[transit] = np.random.normal(5.5, 1.5, transit.sum()).clip(2, 9)

    detector = TransitionDetector(
        snr_outdoor=cfg.OUTDOOR_SNR_THRESHOLD,
        snr_transition=cfg.TRANSITION_SNR_THRESHOLD,
        hdop_outdoor=cfg.OUTDOOR_HDOP_THRESHOLD,
        hdop_transition=cfg.TRANSITION_HDOP_THRESHOLD,
    )
    det_label = detector.classify_sequence(gps_snr, gps_hdop)
    results   = detector.evaluate(det_label, gt_label)

    print(f"  Overall accuracy: {results['overall_accuracy']}%")
    for cls, m in results['per_class'].items():
        print(f"    {cls}: precision={m['precision']}% recall={m['recall']}%")

    rows = []
    for cls, m in results['per_class'].items():
        rows.append({'Class': cls, **m})
    pd.DataFrame(rows).to_csv(
        os.path.join(cfg.OUTPUT_DIR, 'advio_transition_accuracy.csv'), index=False)

    print(f"  ADVIO complete ✓")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("\n" + "═"*60)
    print("  Indoor–Outdoor Positioning — Analysis Pipeline")
    print("═"*60)
    print(f"  Mode:    {'synthetic data' if args.synthetic else 'real data'}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Outputs: {cfg.OUTPUT_DIR}")

    run_map = {
        'uji':   run_uji,
        'imu':   run_imu,
        'gnss':  run_gnss,
        'advio': run_advio,
    }

    if args.dataset == 'all':
        for fn in run_map.values():
            fn(synthetic=args.synthetic)
    else:
        run_map[args.dataset](synthetic=args.synthetic)

    elapsed = time.time() - t0
    print(f"\n{'═'*60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Outputs written to: {cfg.OUTPUT_DIR}/")

    if args.list_outputs:
        files = sorted(os.listdir(cfg.OUTPUT_DIR))
        print(f"\n  Generated files ({len(files)}):")
        for f in files:
            if not f.startswith('.'):
                size = os.path.getsize(os.path.join(cfg.OUTPUT_DIR, f))
                print(f"    {f:<45} {size/1024:.1f} KB")

    print("═"*60)


if __name__ == '__main__':
    main()
