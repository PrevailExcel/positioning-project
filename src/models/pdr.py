"""
src/models/pdr.py
──────────────────
Pedestrian Dead Reckoning (PDR) implementation.

Components
----------
1. Step detection  — threshold-based peak detection on |acceleration|
2. Step length     — Weinberg (2002) biomechanical model
3. Heading         — gyroscope Z-axis integration
4. Position update — polar-to-Cartesian displacement

References
----------
Weinberg, H. (2002). Using the ADXL202 in Pedometer and Personal
Navigation Applications. Analog Devices AN-602.

Harle, R. (2013). A Survey of Indoor Inertial Positioning Systems
for Pedestrians. IEEE Communications Surveys & Tutorials.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def butter_lowpass(data, cutoff_hz, fs_hz, order=4):
    """
    Apply a zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    data : np.ndarray
    cutoff_hz : float
    fs_hz : float
    order : int

    Returns
    -------
    np.ndarray — filtered signal
    """
    nyq = 0.5 * fs_hz
    b, a = butter(order, cutoff_hz / nyq, btype='low')
    return filtfilt(b, a, data)


def compute_magnitude(acc_x, acc_y, acc_z):
    """
    Compute 3-axis acceleration magnitude.

    |a| = sqrt(ax² + ay² + az²)
    """
    return np.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2)


def detect_steps(acc_magnitude, fs_hz, threshold=10.1, min_distance_s=0.4, prominence=0.3):
    """
    Detect foot-strike events (steps) from acceleration magnitude.

    Algorithm: find local maxima above a threshold, separated by at
    least min_distance_s seconds (prevents double-counting one step).

    Parameters
    ----------
    acc_magnitude : np.ndarray
        Filtered acceleration magnitude (m/s²).
    fs_hz : float
        Sampling frequency (Hz).
    threshold : float
        Minimum peak height (m/s²). Typical walking: ~10.1 m/s².
    min_distance_s : float
        Minimum time between consecutive steps (seconds).
    prominence : float
        Minimum peak prominence (m/s²).

    Returns
    -------
    peak_indices : np.ndarray
        Sample indices of detected steps.
    properties : dict
        Peak detection metadata from scipy.
    """
    min_distance_samples = int(min_distance_s * fs_hz)
    peak_indices, properties = find_peaks(
        acc_magnitude,
        height=threshold,
        distance=min_distance_samples,
        prominence=prominence,
    )
    return peak_indices, properties


def estimate_step_length(acc_magnitude, peak_idx, window=20, K=0.50):
    """
    Estimate step length using the Weinberg biomechanical model.

    L = K × (a_max − a_min) ^ 0.25

    where a_max and a_min are the maximum and minimum acceleration
    values within a window around the detected step peak.

    Parameters
    ----------
    acc_magnitude : np.ndarray
    peak_idx : int
        Sample index of the detected step.
    window : int
        Half-window in samples around the peak to evaluate.
    K : float
        Subject-specific constant. Typical range: 0.40–0.55.

    Returns
    -------
    float — estimated step length in metres.
    """
    lo = max(0, peak_idx - window)
    hi = min(len(acc_magnitude), peak_idx + window)
    segment = acc_magnitude[lo:hi]
    a_max = segment.max()
    a_min = segment.min()
    return K * ((a_max - a_min) ** 0.25)


def integrate_heading(gyro_z, fs_hz):
    """
    Integrate gyroscope Z-axis to obtain heading (yaw) over time.

    heading[t] = heading[t-1] + gyro_z[t] * dt

    Note: gyroscope bias causes heading to drift linearly over time.
    A constant bias of b rad/s produces b × T radians of error
    after T seconds.

    Parameters
    ----------
    gyro_z : np.ndarray
        Angular velocity around vertical axis (rad/s).
    fs_hz : float

    Returns
    -------
    np.ndarray — cumulative heading in radians.
    """
    dt = 1.0 / fs_hz
    heading = np.zeros(len(gyro_z))
    for i in range(1, len(gyro_z)):
        heading[i] = heading[i - 1] + gyro_z[i] * dt
    return heading


class PDR:
    """
    Pedestrian Dead Reckoning (PDR) engine.

    Integrates step detection, step length estimation, and heading
    from gyroscope to produce a 2D position trajectory.

    Parameters
    ----------
    fs_hz : float
        IMU sampling frequency.
    step_threshold : float
        Step detection threshold (m/s²).
    step_K : float
        Weinberg constant.
    lpf_cutoff : float
        Low-pass filter cutoff frequency (Hz).
    """

    def __init__(self, fs_hz=100, step_threshold=10.1, step_K=0.50, lpf_cutoff=5.0):
        self.fs          = fs_hz
        self.threshold   = step_threshold
        self.K           = step_K
        self.lpf_cutoff  = lpf_cutoff

    def run(self, acc_x, acc_y, acc_z, gyro_z, start_x=0.0, start_y=0.0, start_heading=0.0):
        """
        Execute the full PDR pipeline on a sensor session.

        Parameters
        ----------
        acc_x, acc_y, acc_z : np.ndarray
            3-axis accelerometer data (m/s²).
        gyro_z : np.ndarray
            Gyroscope Z-axis angular velocity (rad/s).
        start_x, start_y : float
            Known start position in metres.
        start_heading : float
            Known start heading in radians.

        Returns
        -------
        positions : np.ndarray, shape (N_steps+1, 2)
            [x, y] position at each detected step.
        step_indices : np.ndarray
            Sample indices of detected steps.
        step_lengths : list of float
            Estimated length of each step (metres).
        headings_at_steps : list of float
            Heading at each detected step (radians).
        acc_mag_filtered : np.ndarray
            Filtered acceleration magnitude.
        """
        # Step 1: compute and filter acceleration magnitude
        acc_mag = compute_magnitude(acc_x, acc_y, acc_z)
        acc_mag_f = butter_lowpass(acc_mag, self.lpf_cutoff, self.fs)

        # Step 2: detect steps
        step_indices, _ = detect_steps(acc_mag_f, self.fs, threshold=self.threshold)

        # Step 3: integrate gyroscope for heading
        heading = integrate_heading(gyro_z, self.fs)
        heading = np.unwrap(heading)  # avoid wraparound discontinuities

        # Step 4: build trajectory
        positions = [[start_x, start_y]]
        step_lengths = []
        headings_at_steps = []

        for idx in step_indices:
            sl = estimate_step_length(acc_mag_f, idx, K=self.K)
            h  = start_heading + heading[idx]
            new_x = positions[-1][0] + sl * np.cos(h)
            new_y = positions[-1][1] + sl * np.sin(h)
            positions.append([new_x, new_y])
            step_lengths.append(sl)
            headings_at_steps.append(h)

        return (
            np.array(positions),
            step_indices,
            step_lengths,
            headings_at_steps,
            acc_mag_f,
        )

    def drift_analysis(self, pdr_positions, gt_positions):
        """
        Compute cumulative drift between PDR path and ground truth.

        Parameters
        ----------
        pdr_positions : np.ndarray, shape (N, 2)
        gt_positions  : np.ndarray, shape (N, 2)
            Must be same length (align beforehand).

        Returns
        -------
        drift : np.ndarray, shape (N,)
            Euclidean error at each step.
        dist_walked : np.ndarray, shape (N,)
            Cumulative distance along ground truth path.
        """
        n = min(len(pdr_positions), len(gt_positions))
        p = pdr_positions[:n]
        g = gt_positions[:n]
        drift = np.sqrt((p[:, 0] - g[:, 0]) ** 2 + (p[:, 1] - g[:, 1]) ** 2)
        diffs = np.diff(g, axis=0, prepend=g[:1])
        dist_walked = np.cumsum(np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2))
        return drift, dist_walked
