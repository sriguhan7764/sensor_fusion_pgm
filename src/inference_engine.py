"""
src/inference_engine.py
Particle filter for DBN-based pose estimation with adaptive reliability weighting.

Key numerical improvement: weights are maintained and updated in log-space
using the log-sum-exp trick to avoid floating-point underflow.

At each time step:
  1. PREDICT  — constant-velocity transition + process noise
  2. UPDATE   — log-weight update using DBN log-likelihoods (log-sum-exp normalisation)
  3. ESTIMATE — weighted mean and covariance
  4. RESAMPLE — systematic resampling when ESS drops below threshold * N
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from src.data_loader import SensorBundle
from src.dbn_model import DBNModel
from src.reliability_estimator import ReliabilityScores
from src.utils import systematic_resample, weighted_covariance


# ─────────────────────────────────────────────────────────────────────────────
# Data structure
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PoseEstimate:
    """Result of one particle filter step.

    Fields
    ------
    position           : weighted-mean position [px, py, pz]
    velocity           : weighted-mean velocity [vx, vy, vz]
    covariance         : 6×6 weighted state covariance
    uncertainty_norm   : trace of position block cov[:3,:3]
    timestamp          : absolute time in seconds
    frame_idx          : index in the sequence
    particle_positions : (N, 3) particle positions for visualisation, or None
    """
    position           : np.ndarray
    velocity           : np.ndarray
    covariance         : np.ndarray
    uncertainty_norm   : float
    timestamp          : float
    frame_idx          : int
    particle_positions : Optional[np.ndarray]


# ─────────────────────────────────────────────────────────────────────────────
# Particle filter
# ─────────────────────────────────────────────────────────────────────────────

class ParticleFilter:
    """Bootstrap particle filter with log-space weight updates.

    Log-space weight arithmetic prevents the floating-point underflow that
    occurs when multiplying many small probability densities together.

    Normalisation uses the log-sum-exp trick:
        log Z      = max(log_w) + log sum_i exp(log_w_i - max(log_w))
        weights_i  = exp(log_w_i - log Z)

    Parameters
    ----------
    n_particles : int
    dbn_model   : DBNModel
    config      : full project config
    """

    def __init__(self, n_particles: int, dbn_model: DBNModel,
                 config: Dict[str, Any]) -> None:
        self.N          = n_particles
        self.dbn        = dbn_model
        pfcfg           = config['particle_filter']
        self._pos_noise = pfcfg['process_noise_pos']
        self._vel_noise = pfcfg['process_noise_vel']
        self._ess_thr   = pfcfg['ess_threshold']

        self._particles: np.ndarray = np.zeros((n_particles, 6))
        self._log_w:     np.ndarray = np.full(n_particles, -np.log(n_particles))
        self._prev_ts:   Optional[float] = None

    # ── Initialisation ────────────────────────────────────────────────────────

    def initialize(self, initial_bundle: SensorBundle) -> None:
        """Sample initial particles around the first known state.

        Initial distribution: N(state_0, diag([0.1,0.1,0.1,0.05,0.05,0.05]²))
        """
        init_state = np.concatenate([
            initial_bundle.gt_pose[:3],
            initial_bundle.gt_velocity,
        ])
        init_std = np.array([0.1, 0.1, 0.1, 0.05, 0.05, 0.05])
        self._particles = (
            init_state[np.newaxis, :]
            + np.random.randn(self.N, 6) * init_std[np.newaxis, :]
        )
        self._log_w = np.full(self.N, -np.log(self.N))
        self._prev_ts = initial_bundle.timestamp

    # ── Single step ──────────────────────────────────────────────────────────

    def step(self, bundle: SensorBundle,
             reliability: ReliabilityScores, dt: float) -> PoseEstimate:
        """Run one predict-update-resample cycle.

        Args:
            bundle:      current SensorBundle.
            reliability: per-sensor reliability from the MLP estimator.
            dt:          time step in seconds.

        Returns:
            PoseEstimate.
        """
        # ── 1. PREDICT ───────────────────────────────────────────────────
        Q_std = np.array(
            [self._pos_noise] * 3 + [self._vel_noise] * 3
        )
        predicted = np.zeros_like(self._particles)
        for i in range(self.N):
            predicted[i] = self.dbn.transition(self._particles[i], bundle.imu, dt)
        noise = np.random.randn(self.N, 6) * Q_std[np.newaxis, :]
        self._particles[:] = predicted + noise

        # ── 2. UPDATE (log-space) ─────────────────────────────────────────
        # Compute log-likelihoods for each particle
        log_lh = np.array([
            self.dbn.log_combined_likelihood(
                self._particles[i], bundle, reliability, dt
            )
            for i in range(self.N)
        ])

        # Accumulate into log-weights
        self._log_w += log_lh

        # Normalise using log-sum-exp trick
        log_max = np.max(self._log_w)
        self._log_w -= log_max                        # shift for stability
        self._log_w -= np.log(np.sum(np.exp(self._log_w)))  # normalise

        weights = np.exp(self._log_w)

        # Guard against NaN/inf
        if not np.isfinite(weights).all() or weights.sum() < 1e-300:
            self._log_w = np.full(self.N, -np.log(self.N))
            weights     = np.full(self.N, 1.0 / self.N)

        # ── 3. ESTIMATE ──────────────────────────────────────────────────
        mean = np.average(self._particles, weights=weights, axis=0)
        cov  = weighted_covariance(self._particles, weights, mean)
        unc  = float(np.trace(cov[:3, :3]))

        # ── 4. RESAMPLE ──────────────────────────────────────────────────
        ess = 1.0 / (np.sum(weights ** 2) + 1e-300)
        if ess < self._ess_thr * self.N:
            idxs = systematic_resample(weights)
            self._particles = self._particles[idxs]
            self._log_w     = np.full(self.N, -np.log(self.N))

        return PoseEstimate(
            position           = mean[:3].copy(),
            velocity           = mean[3:6].copy(),
            covariance         = cov,
            uncertainty_norm   = unc,
            timestamp          = bundle.timestamp,
            frame_idx          = bundle.frame_idx,
            particle_positions = self._particles[:, :3].copy(),
        )
