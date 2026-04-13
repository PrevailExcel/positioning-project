"""
src/preprocessing/gnss_processor.py
─────────────────────────────────────
Google Smartphone Decimeter Challenge dataset loader and preprocessor.

Dataset source: https://www.kaggle.com/competitions/google-smartphone-decimeter-challenge
Ground truth: NovAtel SPAN reference receiver (centimetre-level accuracy)

File structure (Kaggle)
───────────────────────
Each route has:
  device_gnss.csv     — raw GNSS measurements (pseudorange, carrier phase)
  device_imu.csv      — IMU at 200 Hz
  ground_truth.csv    — reference positions at 1 Hz (lat, lon, alt)

This processor works with derived position CSVs (lat/lon/timestamp).
For raw pseudorange processing, a dedicated GNSS engine is required.

Preprocessing steps
────────────────────
1. Load GPS position and ground truth files
2. Convert WGS84 lat/lon to local ENU (East-North-Up) metres
3. Identify signal loss epochs (large HDOP or missing fix)
4. Identify multipath zones (elevated HDOP, urban canyon markers)
5. Compute per-epoch error vs ground truth
6. Prepare Kalman filter input with adaptive noise per epoch
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config as cfg


# WGS84 ellipsoid constants
_WGS84_A  = 6378137.0         # semi-major axis (m)
_WGS84_E2 = 6.6943799901e-3   # first eccentricity squared


def latlon_to_enu(lat, lon, lat0, lon0, alt=0, alt0=0):
    """
    Convert WGS84 latitude/longitude to local ENU (East-North-Up) metres.

    Uses a flat-Earth approximation valid for distances < ~50 km.

    Parameters
    ----------
    lat, lon : float or np.ndarray
        Target coordinates (degrees).
    lat0, lon0 : float
        Reference (anchor) coordinates (degrees).
    alt, alt0 : float
        Altitude above ellipsoid (metres). Default 0.

    Returns
    -------
    east, north, up : float or np.ndarray (metres)
    """
    lat_rad  = np.radians(lat)
    lat0_rad = np.radians(lat0)
    lon0_rad = np.radians(lon0)

    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(lat0_rad)

    north = (lat - lat0) * m_per_deg_lat
    east  = (lon - lon0) * m_per_deg_lon
    up    = alt - alt0
    return east, north, up


def load_gnss_route(gnss_csv, gt_csv, anchor_lat=None, anchor_lon=None):
    """
    Load a single Decimeter Challenge route into ENU coordinates.

    Parameters
    ----------
    gnss_csv : str
        Path to raw/baseline GPS positions CSV.
        Expected columns: millisSinceGpsEpoch, latDeg, lngDeg, [hDop]
    gt_csv : str
        Path to ground truth CSV.
        Expected columns: millisSinceGpsEpoch, latDeg, lngDeg
    anchor_lat, anchor_lon : float or None
        ENU origin. Defaults to mean ground truth position.

    Returns
    -------
    df : pd.DataFrame with columns:
        t_s, raw_x, raw_y, gt_x, gt_y, error_m, hdop
    """
    df_gps = pd.read_csv(gnss_csv)
    df_gt  = pd.read_csv(gt_csv)

    # Merge on timestamp
    df = pd.merge(df_gps, df_gt, on='millisSinceGpsEpoch',
                  suffixes=('_gps', '_gt'))

    anchor_lat = anchor_lat or df_gt['latDeg'].mean()
    anchor_lon = anchor_lon or df_gt['lngDeg'].mean()

    raw_x, raw_y, _ = latlon_to_enu(
        df['latDeg_gps'].values, df['lngDeg_gps'].values, anchor_lat, anchor_lon)
    gt_x, gt_y, _ = latlon_to_enu(
        df['latDeg_gt'].values,  df['lngDeg_gt'].values,  anchor_lat, anchor_lon)

    df['t_s']     = (df['millisSinceGpsEpoch'] - df['millisSinceGpsEpoch'].min()) / 1000
    df['raw_x']   = raw_x
    df['raw_y']   = raw_y
    df['gt_x']    = gt_x
    df['gt_y']    = gt_y
    df['error_m'] = np.sqrt((raw_x - gt_x)**2 + (raw_y - gt_y)**2)
    if 'hDop' in df.columns:
        df['hdop'] = df['hDop']
    else:
        df['hdop'] = np.nan

    return df[['t_s', 'raw_x', 'raw_y', 'gt_x', 'gt_y', 'error_m', 'hdop']]


def identify_signal_loss(df, hdop_threshold=8.0, error_threshold=15.0):
    """
    Flag epochs with likely GPS signal loss.

    An epoch is flagged if HDOP > hdop_threshold OR
    position error jumps by more than error_threshold metres.

    Returns
    -------
    np.ndarray of bool — True where signal is likely lost.
    """
    loss_mask = np.zeros(len(df), dtype=bool)
    if 'hdop' in df.columns and not df['hdop'].isna().all():
        loss_mask |= df['hdop'].fillna(99) > hdop_threshold
    if 'error_m' in df.columns:
        loss_mask |= df['error_m'] > error_threshold
    return loss_mask


def accuracy_metrics(error_m):
    """
    Compute standard positioning accuracy metrics.

    Parameters
    ----------
    error_m : np.ndarray — per-epoch Euclidean errors (metres).

    Returns
    -------
    dict with mae, rmse, median, p75, p90, p95, min, max, std.
    """
    return {
        'mae':    round(float(np.mean(error_m)),                 3),
        'rmse':   round(float(np.sqrt(np.mean(error_m**2))),     3),
        'median': round(float(np.median(error_m)),               3),
        'p75':    round(float(np.percentile(error_m, 75)),       3),
        'p90':    round(float(np.percentile(error_m, 90)),       3),
        'p95':    round(float(np.percentile(error_m, 95)),       3),
        'min':    round(float(error_m.min()),                    3),
        'max':    round(float(error_m.max()),                    3),
        'std':    round(float(error_m.std()),                    3),
        'n':      int(len(error_m)),
    }
