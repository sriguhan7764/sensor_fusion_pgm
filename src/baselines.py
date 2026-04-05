"""
src/baselines.py
Two baseline methods with the same step() interface as ParticleFilter:

1. ExtendedKalmanFilter   — classic EKF with fixed noise matrices.
   GPS update is SKIPPED when bundle.gps_obs is None → intentional drift.

2. FixedReliabilityParticleFilter — identical to ParticleFilter but always
   uses reliability = (1.0, 1.0, 1.0, 1.0).  Shows the benefit of the
   learned reliability over naive fixed-noise fusion.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional

from src.data_loader import SensorBundle
from src.dbn_model import DBNModel
from src.reliability_estimator import ReliabilityScores
from src.inference_engine import ParticleFilter, PoseEstimate


# ─────────────────────────────────────────────────────────────────────────────
# Extended Kalman Filter
# ─────────────────────────────────────────────────────────────────────────────

class ExtendedKalmanFilter:
    """Constant-velocity EKF with IMU acceleration input.

    State:  x = [px, py, pz, vx, vy, vz]
    Input:  u = [ax, ay, az]   (IMU linear acceleration)
    Process model (linear):
        F = [[I  dt*I],
             [0    I  ]]
        x_{t+1} = F x_t + [0, u*dt]^T + w_t
    Observations:
        Camera: H_cam = [I  0]   — observes position
        GPS:    H_gps = [I  0]   — observes position  (skipped when None)
        Depth:  H_dep = row 2 of [I 0]                — observes z only

    Fixed R matrices use the base std values from config.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        scfg = config['sensor_simulation']
        cam_std   = scfg['camera_base_std']
        gps_std   = scfg['gps_base_std']
        depth_std = scfg['depth_base_std']
        pncfg     = config['particle_filter']
        pos_n     = pncfg['process_noise_pos']
        vel_n     = pncfg['process_noise_vel']   # increased for constant-vel model

        # Fixed observation noise matrices
        self._R_cam   = np.eye(3) * cam_std   ** 2
        self._R_gps   = np.eye(3) * gps_std   ** 2
        self._R_depth = np.array([[depth_std ** 2]])

        # Process noise matrix Q (6×6)
        q_diag    = [pos_n**2] * 3 + [vel_n**2] * 3
        self._Q   = np.diag(q_diag)

        # State and covariance
        self._x: np.ndarray = np.zeros(6)
        self._P: np.ndarray = np.eye(6) * 0.1
        self._initialized    = False

    # ── Initialisation ────────────────────────────────────────────────────────

    def initialize(self, initial_bundle: SensorBundle) -> None:
        """Initialise state from first ground-truth pose."""
        self._x = np.concatenate([
            initial_bundle.gt_pose[:3],
            initial_bundle.gt_velocity,
        ])
        self._P = np.eye(6) * 0.01
        self._initialized = True

    # ── Single step ──────────────────────────────────────────────────────────

    def step(self, bundle: SensorBundle,
             reliability: ReliabilityScores,   # ignored by EKF
             dt: float) -> PoseEstimate:
        """Run one EKF predict-update step.

        reliability is accepted (for interface compatibility) but not used.
        GPS update is COMPLETELY SKIPPED when gps_obs is None.
        """
        # ── Predict ──────────────────────────────────────────────────────
        # Constant-velocity prediction (no IMU integration —
        # raw IMU includes gravity in body frame, causing z-drift)
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt

        x_pred = F @ self._x           # constant velocity, no control input
        P_pred = F @ self._P @ F.T + self._Q

        # ── Camera update ─────────────────────────────────────────────────
        H_cam = np.zeros((3, 6))
        H_cam[:, :3] = np.eye(3)
        x_pred, P_pred = self._update(x_pred, P_pred, bundle.cam_obs, H_cam, self._R_cam)

        # ── GPS update (skip if None) ─────────────────────────────────────
        if bundle.gps_obs is not None:
            x_pred, P_pred = self._update(x_pred, P_pred, bundle.gps_obs, H_cam, self._R_gps)

        # ── Depth update ──────────────────────────────────────────────────
        H_dep = np.zeros((1, 6))
        H_dep[0, 2] = 1.0
        depth_obs = np.array([bundle.depth_obs])
        x_pred, P_pred = self._update(x_pred, P_pred, depth_obs, H_dep, self._R_depth)

        self._x = x_pred
        self._P = P_pred

        unc = float(np.trace(P_pred[:3, :3]))

        return PoseEstimate(
            position           = self._x[:3].copy(),
            velocity           = self._x[3:6].copy(),
            covariance         = self._P.copy(),
            uncertainty_norm   = unc,
            timestamp          = bundle.timestamp,
            frame_idx          = bundle.frame_idx,
            particle_positions = None,
        )

    @staticmethod
    def _update(x: np.ndarray, P: np.ndarray,
                z: np.ndarray, H: np.ndarray,
                R: np.ndarray):
        """Standard EKF measurement update.

        K = P H^T (H P H^T + R)^{-1}
        x = x + K (z - H x)
        P = (I - K H) P
        """
        S    = H @ P @ H.T + R
        K    = P @ H.T @ np.linalg.inv(S)
        innov = z - H @ x
        x_new = x + K @ innov
        P_new = (np.eye(len(x)) - K @ H) @ P
        return x_new, P_new


# ─────────────────────────────────────────────────────────────────────────────
# Fixed-reliability particle filter
# ─────────────────────────────────────────────────────────────────────────────

class FixedReliabilityParticleFilter(ParticleFilter):
    """Particle filter that always uses reliability = 1.0 for all sensors.

    This is the 'dumb' baseline: it fuses all sensors with equal weight,
    trusting the camera even during degradation and GPS during outage.
    By comparing with learned reliability we demonstrate the benefit of MLP-
    based reliability estimation.
    """

    _FULL_RELIABILITY = ReliabilityScores(
        camera=1.0, imu=1.0, gps=1.0, depth=1.0
    )

    def step(self, bundle: SensorBundle,
             reliability: ReliabilityScores,   # ignored
             dt: float) -> PoseEstimate:
        """Override step() to force full reliability regardless of input."""
        return super().step(bundle, self._FULL_RELIABILITY, dt)
