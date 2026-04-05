"""
src/dbn_model.py
Dynamic Bayesian Network model: state transition and multi-sensor log-likelihoods.

Core Innovation
---------------
sigma = base_std[sensor] / (reliability + eps)

When reliability = 1.0 → sigma = base_std   (sensor fully trusted)
When reliability → 0   → sigma → ∞           (sensor effectively ignored)

No if/else switching — the math handles exclusion continuously and gracefully.

Numerical approach: work in log-space throughout to avoid underflow.

State vector: x = [px, py, pz, vx, vy, vz]
"""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal
from typing import Dict, Optional

from src.data_loader import SensorBundle
from src.reliability_estimator import ReliabilityScores


# ─────────────────────────────────────────────────────────────────────────────
# DBN Model
# ─────────────────────────────────────────────────────────────────────────────

class DBNModel:
    """Encapsulates the DBN transition and observation log-likelihood functions.

    Transition model
    ----------------
    Constant-velocity model (no IMU acceleration integration):
        p_{t+1} = p_t + v_t * dt
        v_{t+1} = v_t

    Rationale: The EuRoC IMU measures acceleration in body frame including
    gravity (~9.8 m/s²). Without attitude estimation, naive integration of
    IMU accelerations into world-frame velocity causes catastrophic drift.
    The constant-velocity assumption is compensated by process noise that
    represents unmodelled dynamics.

    Observations
    ------------
    Camera:  position residual (3D)
    GPS:     position residual (3D)   — skipped when gps_obs is None
    Depth:   z-position residual (1D)

    All likelihoods are computed in log-space and combined by summation
    (= multiplication of probability densities).
    """

    # Minimum / maximum sigma for numerical safety
    _SIGMA_MIN = 1e-4
    _SIGMA_MAX = 1e3

    def __init__(self, config: Dict) -> None:
        scfg = config['sensor_simulation']
        self._base_stds: Dict[str, float] = {
            'camera': scfg['camera_base_std'],
            'imu':    scfg['imu_base_std'],
            'gps':    scfg['gps_base_std'],
            'depth':  scfg['depth_base_std'],
        }

    # ── State transition ─────────────────────────────────────────────────────

    def transition(self, state: np.ndarray, imu: np.ndarray, dt: float) -> np.ndarray:
        """Constant-velocity prediction.

        We do NOT integrate IMU accelerations because the EuRoC IMU measurements
        are in body frame and include gravity. Without attitude, naive integration
        would cause the z-velocity to grow at 9.8 m/s per second.

        Unmodeled dynamics are handled by the process noise Q in the particle
        filter, with vel_noise large enough to represent drone manoeuvres.

        Args:
            state: (6,) array [px, py, pz, vx, vy, vz].
            imu:   (6,) array [wx, wy, wz, ax, ay, az]  (used only in transition context).
            dt:    time step in seconds.

        Returns:
            (6,) predicted state under constant-velocity assumption.
        """
        pos = state[:3]
        vel = state[3:6]
        new_pos = pos + vel * dt
        new_vel = vel.copy()   # constant velocity
        return np.concatenate([new_pos, new_vel])

    # ── Log-likelihood per sensor ────────────────────────────────────────────

    def log_sensor_likelihood(
        self,
        z_obs:       np.ndarray,
        z_pred:      np.ndarray,
        reliability: float,
        sensor_name: str,
    ) -> float:
        """Compute the log Gaussian observation likelihood for one sensor.

        Core innovation:
            sigma = base_std[sensor] / (reliability + eps)
            log_L = log N(z_obs; z_pred, sigma^2 * I)

        High reliability → small sigma → sensor strongly constrains the state.
        Low  reliability → large sigma → sensor contributes almost nothing.

        No upper clip is applied so that particles near the observation
        are correctly up-weighted relative to distant particles.

        Args:
            z_obs:       observed measurement vector.
            z_pred:      predicted measurement from particle state.
            reliability: scalar in [0, 1].
            sensor_name: key into _base_stds dict.

        Returns:
            Log-likelihood (can be positive for tight distributions).
        """
        base_std = self._base_stds[sensor_name]
        sigma    = base_std / (reliability + 1e-6)
        sigma    = float(np.clip(sigma, self._SIGMA_MIN, self._SIGMA_MAX))

        z_obs  = np.asarray(z_obs,  dtype=float)
        z_pred = np.asarray(z_pred, dtype=float)
        dim    = z_obs.shape[0]

        cov = np.eye(dim) * sigma ** 2

        try:
            log_l = float(multivariate_normal.logpdf(z_obs, mean=z_pred, cov=cov))
        except Exception:
            log_l = -500.0

        # Clip only at lower bound to prevent underflow; preserve upper values
        return max(log_l, -500.0)

    # ── Combined log-likelihood ──────────────────────────────────────────────

    def log_combined_likelihood(
        self,
        particle_state: np.ndarray,
        bundle:         SensorBundle,
        reliability:    ReliabilityScores,
        dt:             float,
    ) -> float:
        """Sum of log-likelihoods from all available sensors.

        Sensors:
        - Camera:  position residual
        - GPS:     position residual  (skipped when bundle.gps_obs is None)
        - Depth:   depth scalar residual

        IMU is NOT included as an observation — it is the motion model input.
        Including raw IMU accelerations (with gravity) as a velocity observation
        would cause systematic weight collapse.

        Args:
            particle_state: (6,) [px, py, pz, vx, vy, vz].
            bundle:         current SensorBundle.
            reliability:    ReliabilityScores from MLP estimator.
            dt:             time step in seconds.

        Returns:
            Sum of log-likelihoods (log of the joint likelihood under independence).
        """
        pos_pred = particle_state[:3]
        log_L    = 0.0

        # Camera observation (always present)
        log_L += self.log_sensor_likelihood(
            bundle.cam_obs, pos_pred, reliability.camera, 'camera'
        )

        # GPS observation (skip if not available)
        if bundle.gps_obs is not None:
            log_L += self.log_sensor_likelihood(
                bundle.gps_obs, pos_pred, reliability.gps, 'gps'
            )

        # Depth observation (scalar z)
        log_L += self.log_sensor_likelihood(
            np.array([bundle.depth_obs]),
            np.array([pos_pred[2]]),
            reliability.depth,
            'depth',
        )

        return log_L

    # ── Legacy interface (kept for test compatibility) ────────────────────────

    def sensor_likelihood(
        self,
        z_obs:       np.ndarray,
        z_pred:      np.ndarray,
        reliability: float,
        sensor_name: str,
    ) -> float:
        """Return exp(log_sensor_likelihood). Provided for test compatibility."""
        return float(np.exp(self.log_sensor_likelihood(
            z_obs, z_pred, reliability, sensor_name
        )))

    def combined_likelihood(
        self,
        particle_state: np.ndarray,
        bundle:         SensorBundle,
        reliability:    ReliabilityScores,
        dt:             float,
    ) -> float:
        """Return exp(log_combined_likelihood). Provided for test compatibility."""
        log_l = self.log_combined_likelihood(particle_state, bundle, reliability, dt)
        return max(float(np.exp(log_l)), 1e-300)
