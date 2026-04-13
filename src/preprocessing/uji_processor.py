"""
src/preprocessing/uji_processor.py
────────────────────────────────────
UJIIndoorLoc dataset loader and preprocessor.

Dataset source: UCI ML Repository
URL: https://archive.ics.uci.edu/dataset/310/ujiindoorloc

Structure
---------
- 529 WAP columns (WAP001–WAP529): RSSI values
    100  = access point not detected (no signal)
    −104 to 0 = signal strength in dBm
- BuildingID: 0, 1, 2
- Floor: 0–4
- Latitude, Longitude: WGS84 coordinates

Preprocessing steps applied
----------------------------
1. Load CSV files for training and validation sets
2. Identify WAP columns (WAPXXX naming convention)
3. Replace no-signal value (100) with −110 dBm for model input
4. Compute per-AP activity (fraction of samples where AP is detected)
5. Encode labels (BuildingID, Floor) as integers
6. Generate dataset summary and RSSI statistics
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config as cfg


NO_SIGNAL_RAW   = 100       # original encoding in UJIIndoorLoc
NO_SIGNAL_MODEL = -110.0    # replacement for model training


def load_uji(train_path=None, val_path=None):
    """
    Load UJIIndoorLoc CSV files.

    Parameters
    ----------
    train_path : str or None
        Path to trainingData.csv. Defaults to cfg.UJI_TRAIN_CSV.
    val_path : str or None
        Path to validationData.csv. Defaults to cfg.UJI_VAL_CSV.

    Returns
    -------
    df_train, df_val : pd.DataFrame
    """
    train_path = train_path or cfg.UJI_TRAIN_CSV
    val_path   = val_path   or cfg.UJI_VAL_CSV
    df_train = pd.read_csv(train_path)
    df_val   = pd.read_csv(val_path)
    print(f"  Loaded training:   {df_train.shape[0]:,} samples")
    print(f"  Loaded validation: {df_val.shape[0]:,} samples")
    return df_train, df_val


def get_wap_columns(df):
    """Return list of WAP column names."""
    return [c for c in df.columns if c.startswith('WAP')]


def preprocess(df, wap_cols=None, replace_no_signal=True):
    """
    Apply standard UJIIndoorLoc preprocessing.

    Parameters
    ----------
    df : pd.DataFrame
    wap_cols : list or None
        WAP columns to process. Inferred if None.
    replace_no_signal : bool
        If True, replace 100 with NO_SIGNAL_MODEL (−110 dBm).

    Returns
    -------
    df_proc : pd.DataFrame — preprocessed copy.
    wap_cols : list — WAP column names.
    """
    df_proc  = df.copy()
    wap_cols = wap_cols or get_wap_columns(df)

    if replace_no_signal:
        df_proc[wap_cols] = df_proc[wap_cols].replace(NO_SIGNAL_RAW, NO_SIGNAL_MODEL)

    return df_proc, wap_cols


def rssi_statistics(df, wap_cols):
    """
    Compute RSSI statistics excluding no-signal values.

    Returns
    -------
    dict of statistics.
    """
    rssi_vals = df[wap_cols].values.flatten()
    active    = rssi_vals[rssi_vals != NO_SIGNAL_RAW]
    n_total   = rssi_vals.size
    n_active  = active.size

    return {
        'n_total_readings':  n_total,
        'n_active_readings': n_active,
        'n_no_signal':       n_total - n_active,
        'sparsity_pct':      round((n_total - n_active) / n_total * 100, 2),
        'mean_dBm':          round(active.mean(), 3),
        'std_dBm':           round(active.std(), 3),
        'min_dBm':           round(active.min(), 3),
        'max_dBm':           round(active.max(), 3),
        'median_dBm':        round(np.median(active), 3),
        'p25_dBm':           round(np.percentile(active, 25), 3),
        'p75_dBm':           round(np.percentile(active, 75), 3),
        'avg_active_aps_per_sample': round(n_active / len(df), 2),
    }


def ap_activity(df, wap_cols):
    """
    Compute the fraction of samples in which each AP is detected.

    Returns
    -------
    pd.Series — AP activity ratio, sorted descending.
    """
    return ((df[wap_cols] != NO_SIGNAL_RAW).sum() / len(df)).sort_values(ascending=False)


def dataset_summary(df_train, df_val, wap_cols):
    """
    Return a summary dict for the dataset overview table.
    """
    return {
        'training_samples':   len(df_train),
        'validation_samples': len(df_val),
        'n_wap':              len(wap_cols),
        'n_buildings':        df_train['BuildingID'].nunique(),
        'floors_building_0':  df_train[df_train['BuildingID']==0]['Floor'].nunique(),
        'floors_building_1':  df_train[df_train['BuildingID']==1]['Floor'].nunique(),
        'floors_building_2':  df_train[df_train['BuildingID']==2]['Floor'].nunique(),
        'lat_range':          (df_train['Latitude'].min(), df_train['Latitude'].max()),
        'lon_range':          (df_train['Longitude'].min(), df_train['Longitude'].max()),
    }
