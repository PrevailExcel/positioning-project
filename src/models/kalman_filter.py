"""
src/models/kalman_filter.py
────────────────────────────
General-purpose discrete Kalman Filter for 2D position tracking.

State vector: [x, y, vx, vy]
Measurement:  [x, y]  (GPS/WiFi position)

References
----------
Welch, G. & Bishop, G. (2006). An Introduction to the Kalman Filter.
UNC Chapel Hill, TR 95-041.

Zarchan, P. & Musoff, H. (2009). Fundamentals of Kalman Filtering:
A Practical Approach. AIAA.
"""

import numpy as np


class KalmanFilter2D:
    """
    Constant-velocity Kalman filter for 2D position estimation.

    Designed for use with GPS, WiFi, or fused position measurements.
    Supports adaptive measurement noise covariance (e.g. for multipath
    or signal loss events) and predict-only mode (no update step).

    Parameters
    ----------
    dt : float
        Time step between measurements (seconds). Default 1.0 for GPS @ 1 Hz.
    process_noise : float
        Diagonal value for the process noise covariance matrix Q.
        Lower = smoother but slower to respond to real motion changes.
    meas_noise_default : float
        Default diagonal value for measurement noise covariance R.
        Corresponds to σ² of position measurement noise (metres²).
    init_state : array-like, shape (4,), optional
        Initial state [x0, y0, vx0, vy0]. Defaults to zeros.
    init_cov : float
        Initial state uncertainty (diagonal of P0). Default 4.0.
    """

    def __init__(
        self,
        dt=1.0,
        process_noise=0.08,
        meas_noise_default=4.0,
        init_state=None,
        init_cov=4.0,
    ):
        self.dt = dt
        self.q  = process_noise
        self.r_default = meas_noise_default

        # State transition matrix (constant velocity model)
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=float)

        # Measurement matrix — observe x, y only
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        # Process noise covariance
        self.Q = np.diag([self.q, self.q, self.q * 0.25, self.q * 0.25])

        # State and covariance
        self.X = np.zeros(4) if init_state is None else np.array(init_state, dtype=float)
        self.P = np.eye(4) * init_cov

    def predict(self):
        """Propagate state forward one time step."""
        self.X = self.A @ self.X
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.X.copy()

    def update(self, measurement, meas_noise=None):
        """
        Correct state with a position measurement.

        Parameters
        ----------
        measurement : array-like, shape (2,)
            Observed [x, y] position.
        meas_noise : float or None
            Override measurement noise diagonal. Uses default if None.
        """
        R = np.diag([
            meas_noise if meas_noise else self.r_default,
            meas_noise if meas_noise else self.r_default,
        ])
        Z = np.array(measurement, dtype=float)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.X = self.X + K @ (Z - self.H @ self.X)
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.X.copy()

    def step(self, measurement=None, meas_noise=None):
        """
        Combined predict + optional update.

        If measurement is None, only the prediction step is applied
        (predict-only mode — used during GPS signal loss).

        Parameters
        ----------
        measurement : array-like or None
            Position measurement [x, y]. Pass None to skip update.
        meas_noise : float or None
            Measurement noise override.

        Returns
        -------
        x_est, y_est : float
            Estimated position after this step.
        """
        self.predict()
        if measurement is not None:
            self.update(measurement, meas_noise=meas_noise)
        return self.X[0], self.X[1]

    def run(self, measurements_x, measurements_y, meas_noise_per_step=None):
        """
        Run the filter over a full sequence.

        Parameters
        ----------
        measurements_x : array-like, shape (N,)
            X position measurements. Use np.nan for signal loss epochs.
        measurements_y : array-like, shape (N,)
            Y position measurements. Use np.nan for signal loss epochs.
        meas_noise_per_step : array-like or None, shape (N,)
            Per-step measurement noise override. None = use default.

        Returns
        -------
        est_x, est_y : np.ndarray, shape (N,)
            Filtered position estimates.
        """
        n = len(measurements_x)
        est_x = np.zeros(n)
        est_y = np.zeros(n)

        # Initialise from first valid measurement
        for i in range(n):
            if not np.isnan(measurements_x[i]):
                self.X[0] = measurements_x[i]
                self.X[1] = measurements_y[i]
                break

        for k in range(n):
            meas_x = measurements_x[k]
            meas_y = measurements_y[k]
            noise  = meas_noise_per_step[k] if meas_noise_per_step is not None else None

            if np.isnan(meas_x) or np.isnan(meas_y):
                # Signal loss — predict only, do not update
                self.predict()
            else:
                self.step([meas_x, meas_y], meas_noise=noise)

            est_x[k] = self.X[0]
            est_y[k] = self.X[1]

        return est_x, est_y

    @property
    def position(self):
        """Current estimated position [x, y]."""
        return self.X[:2].copy()

    @property
    def velocity(self):
        """Current estimated velocity [vx, vy]."""
        return self.X[2:].copy()
