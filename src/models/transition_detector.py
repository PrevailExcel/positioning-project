"""
src/models/transition_detector.py
───────────────────────────────────
Indoor–outdoor environment transition classifier.

Classification is rule-based using GPS SNR and HDOP thresholds,
with optional barometric pressure gradient for floor detection.

Threshold values are derived from ADVIO dataset analysis and
are consistent with literature on GNSS signal characterisation
in urban and indoor environments.

References
----------
Solin, A. et al. (2018). ADVIO: An Authentic Dataset for Visual-Inertial
Odometry. ECCV 2018.

Groves, P. D. (2013). Principles of GNSS, Inertial, and Multisensor
Integrated Navigation Systems. Artech House.
"""

import numpy as np


# Environment class labels
INDOOR      = 0
TRANSITION  = 1
OUTDOOR     = 2

ENV_NAMES = {INDOOR: 'Indoor', TRANSITION: 'Transition', OUTDOOR: 'Outdoor'}


class TransitionDetector:
    """
    Classifies each GPS epoch as indoor, transition, or outdoor
    using GPS SNR, HDOP, and optional barometric pressure.

    Parameters
    ----------
    snr_outdoor : float
        SNR threshold above which environment is classified outdoor.
        Default 25.0 dB-Hz.
    snr_transition : float
        SNR threshold above which environment is classified as transition
        (if below snr_outdoor). Default 15.0 dB-Hz.
    hdop_outdoor : float
        HDOP below which outdoor classification is confident.
    hdop_transition : float
        HDOP below which transition (rather than indoor) is inferred.
    """

    def __init__(
        self,
        snr_outdoor=25.0,
        snr_transition=15.0,
        hdop_outdoor=3.5,
        hdop_transition=6.0,
    ):
        self.snr_outdoor    = snr_outdoor
        self.snr_transition = snr_transition
        self.hdop_outdoor   = hdop_outdoor
        self.hdop_transition = hdop_transition

    def classify_epoch(self, snr, hdop=None):
        """
        Classify a single GPS epoch.

        Parameters
        ----------
        snr : float
            GPS signal-to-noise ratio (dB-Hz). Use 0 if no fix.
        hdop : float or None
            Horizontal dilution of precision. Use None / large value
            if GPS fix is unavailable.

        Returns
        -------
        int — INDOOR (0), TRANSITION (1), or OUTDOOR (2)
        """
        hdop = hdop if hdop is not None else 99.0

        if snr > self.snr_outdoor and hdop < self.hdop_outdoor:
            return OUTDOOR
        elif snr > self.snr_transition and hdop < self.hdop_transition:
            return TRANSITION
        else:
            return INDOOR

    def classify_sequence(self, snr_array, hdop_array=None):
        """
        Classify a full sequence of GPS epochs.

        Parameters
        ----------
        snr_array : np.ndarray, shape (N,)
        hdop_array : np.ndarray or None, shape (N,)

        Returns
        -------
        labels : np.ndarray, shape (N,)
            Integer labels (0=indoor, 1=transition, 2=outdoor).
        """
        n = len(snr_array)
        labels = np.zeros(n, dtype=int)
        for i in range(n):
            hdop = hdop_array[i] if hdop_array is not None else None
            labels[i] = self.classify_epoch(snr_array[i], hdop)
        return labels

    def detect_transition_points(self, labels):
        """
        Identify sample indices where environment class changes.

        Parameters
        ----------
        labels : np.ndarray

        Returns
        -------
        np.ndarray of indices where transitions occur.
        """
        return np.where(np.diff(labels) != 0)[0]

    def evaluate(self, detected_labels, gt_labels):
        """
        Compute per-class and overall accuracy metrics.

        Parameters
        ----------
        detected_labels : np.ndarray
        gt_labels       : np.ndarray

        Returns
        -------
        dict with keys: overall_accuracy, per_class (dict of class → metrics)
        """
        assert len(detected_labels) == len(gt_labels)
        total   = len(gt_labels)
        correct = (detected_labels == gt_labels).sum()

        per_class = {}
        for cls in [INDOOR, TRANSITION, OUTDOOR]:
            gt_mask   = gt_labels == cls
            det_mask  = detected_labels == cls
            tp = (det_mask & gt_mask).sum()
            fp = (det_mask & ~gt_mask).sum()
            fn = (~det_mask & gt_mask).sum()
            gt_total  = gt_mask.sum()
            precision = tp / max(tp + fp, 1) * 100
            recall    = tp / max(gt_total, 1) * 100
            f1 = 2 * precision * recall / max(precision + recall, 1e-6)
            per_class[ENV_NAMES[cls]] = {
                'gt_count':   int(gt_total),
                'tp':         int(tp),
                'fp':         int(fp),
                'fn':         int(fn),
                'precision':  round(precision, 2),
                'recall':     round(recall, 2),
                'f1':         round(f1, 2),
            }

        return {
            'overall_accuracy': round(correct / total * 100, 2),
            'correct_samples':  int(correct),
            'total_samples':    total,
            'per_class':        per_class,
        }


def detect_floor_changes(pressure_hpa, fs_hz, delta_threshold=0.8):
    """
    Detect floor-level changes from barometric pressure.

    A floor change is inferred when the smoothed pressure drops by
    more than delta_threshold hPa (≈ 8 m altitude) over a short window.

    Each floor is approximately 3–3.5 m tall:
        ΔP ≈ −0.12 hPa per metre → ΔP ≈ −0.4 hPa per floor step

    Parameters
    ----------
    pressure_hpa : np.ndarray
        Barometric pressure readings (hPa).
    fs_hz : float
        Sampling frequency of the barometer.
    delta_threshold : float
        Minimum pressure drop to register as a floor change (hPa).

    Returns
    -------
    floor_change_indices : np.ndarray
        Sample indices where floor transitions are detected.
    altitude_m : np.ndarray
        Derived altitude using the standard barometric formula.
    """
    # Standard barometric altitude formula (ISA standard)
    P0 = 1013.25
    altitude_m = 44330.0 * (1.0 - (pressure_hpa / P0) ** (1.0 / 5.255))

    # Smooth with a window of ~2 seconds to remove HVAC noise
    window = max(1, int(2.0 * fs_hz))
    from scipy.ndimage import uniform_filter1d
    alt_smooth = uniform_filter1d(altitude_m, window)

    # Detect significant altitude changes
    alt_diff = np.abs(np.diff(alt_smooth))
    # Convert delta_threshold from hPa to metres: ~8.4 m/hPa at sea level
    alt_threshold = delta_threshold * 8.4
    floor_change_indices = np.where(alt_diff > alt_threshold)[0]

    return floor_change_indices, altitude_m
