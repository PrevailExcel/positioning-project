"""
src/preprocessing/imu_processor.py
────────────────────────────────────
IMUWiFine dataset loader and preprocessor.

Dataset source: https://github.com/lhelontra/imu-wifi-fine
Sensors: Accelerometer, Gyroscope @ 100 Hz (Android device)
         WiFi RSSI (opportunistic scans)

File format (IMUWiFine CSV columns)
─────────────────────────────────────
timestamp_ns, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z,
[optional: wifi_rssi, wifi_bssid, lat_gt, lon_gt]

Preprocessing steps
────────────────────
1. Load and sort by timestamp
2. Standardise timestamp to elapsed seconds
3. Apply low-pass filter to acceleration channels
4. Compute acceleration magnitude
5. Detect and validate step events
6. Integrate gyroscope for heading
7. Compute noise statistics on static segments
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config as cfg


def load_imu(filepath):
    """
    Load an IMUWiFine session CSV.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    pd.DataFrame with standardised column names and elapsed_s column.
    """
    df = pd.read_csv(filepath)
    df = df.sort_values('timestamp_ns').reset_index(drop=True)
    df['elapsed_s'] = (df['timestamp_ns'] - df['timestamp_ns'].iloc[0]) / 1e9
    return df


def resample_to_hz(df, target_hz, time_col='elapsed_s'):
    """
    Resample DataFrame to a uniform sampling rate via interpolation.

    Parameters
    ----------
    df : pd.DataFrame
    target_hz : float
    time_col : str

    Returns
    -------
    pd.DataFrame at uniform target_hz.
    """
    duration  = df[time_col].max()
    t_uniform = np.arange(0, duration, 1.0 / target_hz)
    df_out = pd.DataFrame({time_col: t_uniform})
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != time_col]
    for col in numeric_cols:
        df_out[col] = np.interp(t_uniform, df[time_col].values, df[col].values)
    return df_out


def butter_lowpass(data, cutoff_hz=5.0, fs_hz=100.0, order=4):
    """Zero-phase Butterworth low-pass filter."""
    nyq = 0.5 * fs_hz
    b, a = butter(order, cutoff_hz / nyq, btype='low')
    return filtfilt(b, a, data)


def preprocess_imu(df, fs_hz=100.0, lpf_cutoff=5.0):
    """
    Apply standard IMU preprocessing pipeline.

    Steps
    -----
    1. Compute acceleration magnitude
    2. Apply low-pass filter
    3. Compute noise estimate from static segments

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
    fs_hz : float
    lpf_cutoff : float

    Returns
    -------
    df_out : pd.DataFrame with added columns:
        acc_mag      — raw magnitude
        acc_mag_f    — filtered magnitude
    """
    df_out = df.copy()
    df_out['acc_mag']   = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df_out['acc_mag_f'] = butter_lowpass(df_out['acc_mag'].values, lpf_cutoff, fs_hz)
    return df_out


def noise_statistics(df, static_mask=None):
    """
    Compute sensor noise statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z.
    static_mask : np.ndarray or None
        Boolean mask for static (standing still) segments.
        If None, uses full signal.

    Returns
    -------
    dict of channel → {mean, std, variance, min, max}
    """
    channels = ['acc_x', 'acc_y', 'acc_z', 'acc_mag', 'gyro_x', 'gyro_y', 'gyro_z']
    stats = {}
    for ch in channels:
        if ch not in df.columns:
            continue
        data = df[ch].values
        if static_mask is not None:
            data = data[static_mask]
        stats[ch] = {
            'mean':     round(float(np.mean(data)), 5),
            'std':      round(float(np.std(data)),  5),
            'variance': round(float(np.var(data)),  6),
            'min':      round(float(np.min(data)),  4),
            'max':      round(float(np.max(data)),  4),
        }
    return stats
