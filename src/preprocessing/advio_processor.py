"""
src/preprocessing/advio_processor.py
──────────────────────────────────────
ADVIO dataset loader and multi-sensor synchroniser.

Dataset source: https://github.com/AaltoVision/ADVIO
Reference: Solin et al. (2018). ADVIO: An Authentic Dataset for
           Visual-Inertial Odometry. ECCV 2018.

Sensor rates (iPhone 6S)
─────────────────────────
Accelerometer:  100 Hz
Gyroscope:      100 Hz
Barometer:      ~100 Hz
GPS:            1 Hz (when available)
Camera:         60 fps (not used in this pipeline)

File naming (per sequence, e.g. advio-01/)
──────────────────────────────────────────
iphone/accelerometer.csv     — timestamp, x, y, z
iphone/gyroscope.csv         — timestamp, x, y, z
iphone/barometer.csv         — timestamp, pressure_kPa
iphone/gps.csv               — timestamp, lat, lon, alt, h_acc, v_acc
ground-truth/pose.csv        — timestamp, tx, ty, tz, qx, qy, qz, qw

Preprocessing steps
────────────────────
1. Load each sensor stream and sort by timestamp
2. Align all streams to a common IMU timebase (100 Hz)
3. Convert barometer from kPa → hPa
4. Derive altitude from pressure using standard barometric formula
5. Compute GPS SNR proxy from horizontal accuracy (h_acc)
6. Label environment (indoor/transition/outdoor) from ground truth
   annotations or GPS availability heuristic
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config as cfg


def load_sequence(sequence_dir):
    """
    Load all sensor streams for one ADVIO sequence.

    Parameters
    ----------
    sequence_dir : str
        Path to the sequence folder (e.g. 'data/ADVIO/advio-01/')

    Returns
    -------
    dict of DataFrames: 'accel', 'gyro', 'baro', 'gps'
    """
    iphone_dir = os.path.join(sequence_dir, 'iphone')
    streams = {}

    accel_path = os.path.join(iphone_dir, 'accelerometer.csv')
    if os.path.exists(accel_path):
        df = pd.read_csv(accel_path, header=None,
                         names=['timestamp', 'acc_x', 'acc_y', 'acc_z'])
        streams['accel'] = df.sort_values('timestamp').reset_index(drop=True)

    gyro_path = os.path.join(iphone_dir, 'gyroscope.csv')
    if os.path.exists(gyro_path):
        df = pd.read_csv(gyro_path, header=None,
                         names=['timestamp', 'gyro_x', 'gyro_y', 'gyro_z'])
        streams['gyro'] = df.sort_values('timestamp').reset_index(drop=True)

    baro_path = os.path.join(iphone_dir, 'barometer.csv')
    if os.path.exists(baro_path):
        df = pd.read_csv(baro_path, header=None,
                         names=['timestamp', 'pressure_kPa'])
        df['pressure_hPa'] = df['pressure_kPa'] * 10.0  # kPa → hPa
        streams['baro'] = df.sort_values('timestamp').reset_index(drop=True)

    gps_path = os.path.join(iphone_dir, 'gps.csv')
    if os.path.exists(gps_path):
        df = pd.read_csv(gps_path, header=None,
                         names=['timestamp', 'lat', 'lon', 'alt',
                                'h_acc', 'v_acc'])
        # GPS fix quality proxy: h_acc > 20m → likely indoor / no fix
        df['gps_valid'] = df['h_acc'] < 20.0
        # SNR proxy from horizontal accuracy (inverse relationship)
        df['snr_proxy'] = np.clip(40 - df['h_acc'] * 0.8, 0, 40)
        streams['gps'] = df.sort_values('timestamp').reset_index(drop=True)

    return streams


def pressure_to_altitude(pressure_hpa, p0_hpa=1013.25):
    """
    Convert barometric pressure to altitude using the
    International Standard Atmosphere (ISA) model.

    h = 44330 × [1 − (P / P₀)^(1/5.255)]

    Parameters
    ----------
    pressure_hpa : np.ndarray
    p0_hpa : float
        Reference pressure at sea level (hPa). Default 1013.25.

    Returns
    -------
    np.ndarray — altitude in metres.
    """
    return 44330.0 * (1.0 - (pressure_hpa / p0_hpa) ** (1.0 / 5.255))


def sync_to_imu_timebase(streams, imu_fs=100.0):
    """
    Interpolate all sensor streams onto the IMU timebase.

    The IMU (accelerometer) defines the master clock.
    All other streams are linearly interpolated to match.

    Parameters
    ----------
    streams : dict — output of load_sequence()
    imu_fs : float

    Returns
    -------
    pd.DataFrame — synchronised multi-sensor DataFrame.
    """
    if 'accel' not in streams:
        raise ValueError("Accelerometer stream required as timebase.")

    t_ref = streams['accel']['timestamp'].values
    df_sync = pd.DataFrame({'timestamp': t_ref})
    df_sync['elapsed_s'] = t_ref - t_ref[0]

    # Accelerometer
    for col in ['acc_x', 'acc_y', 'acc_z']:
        df_sync[col] = streams['accel'][col].values

    # Gyroscope
    if 'gyro' in streams:
        t_g = streams['gyro']['timestamp'].values
        for col in ['gyro_x', 'gyro_y', 'gyro_z']:
            df_sync[col] = np.interp(t_ref, t_g, streams['gyro'][col].values)

    # Barometer
    if 'baro' in streams:
        t_b = streams['baro']['timestamp'].values
        df_sync['pressure_hPa'] = np.interp(
            t_ref, t_b, streams['baro']['pressure_hPa'].values)
        df_sync['altitude_m'] = pressure_to_altitude(df_sync['pressure_hPa'].values)

    # GPS (sparse — forward fill onto IMU grid)
    if 'gps' in streams:
        t_gps   = streams['gps']['timestamp'].values
        df_sync['gps_valid']  = np.interp(t_ref, t_gps,
            streams['gps']['gps_valid'].astype(float).values) > 0.5
        df_sync['snr_proxy']  = np.interp(t_ref, t_gps,
            streams['gps']['snr_proxy'].values)

    return df_sync
