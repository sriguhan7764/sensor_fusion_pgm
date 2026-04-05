"""
src/feature_extractor.py
Extracts normalised [0,1] sensor quality features from SensorBundle sequences.

All features are clipped to [0,1] and designed to serve as inputs to the
MLP reliability estimators. Higher values indicate better sensor quality.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from src.data_loader import SensorBundle


# ─────────────────────────────────────────────────────────────────────────────
# Data structure
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SensorFeatures:
    """All features are floats in [0, 1].  Higher = better sensor quality.

    Camera features
    ---------------
    cam_brightness       : simulated brightness (from SensorBundle directly)
    cam_obs_consistency  : 1 - normalised std of camera observations over last 5 frames
    cam_noise_estimate   : 1 - normalised cam_noise_applied

    IMU features
    ------------
    imu_accel_variance   : 1 - normalised variance of ||accel|| over last 10 frames
    imu_gyro_variance    : 1 - normalised variance of ||gyro||  over last 10 frames
    imu_magnitude        : normalised mean ||accel|| (higher = more motion, still [0,1])

    GPS features
    ------------
    gps_available        : 1.0 when GPS present, 0.0 during outage
    gps_signal_strength  : copy of gps_signal_sim from SensorBundle
    gps_obs_consistency  : 1 - normalised GPS residual vs smoothed trajectory

    Depth features
    --------------
    depth_consistency    : 1 - normalised |depth_obs - smooth_z|
    depth_noise_estimate : 1 - normalised |depth_obs - gt_pose[2]|
    """
    cam_brightness      : float
    cam_obs_consistency : float
    cam_noise_estimate  : float
    imu_accel_variance  : float
    imu_gyro_variance   : float
    imu_magnitude       : float
    gps_available       : float
    gps_signal_strength : float
    gps_obs_consistency : float
    depth_consistency   : float
    depth_noise_estimate: float


# ─────────────────────────────────────────────────────────────────────────────
# Feature extractor
# ─────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """Computes SensorFeatures from a SensorBundle and its recent history.

    Design decisions
    ----------------
    * All features are clipped to [0, 1].
    * _normalize(v, lo, hi)     maps v into [0,1].
    * _inv_normalize(v, lo, hi) maps v into [0,1] inverted (lower error → higher score).
    * History window sizes: camera=5 frames, IMU=10 frames.
    """

    # Normalisation bounds (empirically tuned for EuRoC V1_01_easy)
    _CAM_NOISE_MAX   = 0.5    # max realistic camera noise std
    _GPS_RESID_MAX   = 1.0    # max GPS residual in metres
    _DEPTH_ERR_MAX   = 0.5    # max depth error in metres
    _ACCEL_VAR_MAX   = 10.0   # max accel magnitude variance (m/s²)²
    _GYRO_VAR_MAX    = 1.0    # max gyro magnitude variance  (rad/s)²
    _ACCEL_MAG_MAX   = 20.0   # max mean accel magnitude     m/s²
    _CAM_STD_MAX     = 0.5    # max std of cam observations  m

    # ── Public API ─────────────────────────────────────────────────────────

    def extract_sequence(self, bundles: List[SensorBundle]) -> List[SensorFeatures]:
        """Extract features for every bundle in the sequence.

        Args:
            bundles: full list of SensorBundle objects.

        Returns:
            List[SensorFeatures] of the same length.
        """
        features = []
        for i, bundle in enumerate(bundles):
            history = bundles[max(0, i - 10): i]  # up to 10 previous frames
            features.append(self.extract(bundle, history))
        return features

    def extract(self, bundle: SensorBundle,
                history: List[SensorBundle]) -> SensorFeatures:
        """Extract SensorFeatures for one bundle given recent history.

        Args:
            bundle:  current SensorBundle.
            history: list of up to 10 previous SensorBundles.

        Returns:
            SensorFeatures with all fields in [0, 1].
        """
        # ── Camera ───────────────────────────────────────────────────────
        cam_brightness = float(np.clip(bundle.cam_brightness_sim, 0.0, 1.0))

        cam_obs_consistency = self._cam_consistency(bundle, history)
        cam_noise_estimate  = self._inv_normalize(
            bundle.cam_noise_applied, 0.0, self._CAM_NOISE_MAX
        )

        # ── IMU ───────────────────────────────────────────────────────────
        imu_av, imu_gv, imu_mag = self._imu_features(bundle, history)

        # ── GPS ───────────────────────────────────────────────────────────
        if bundle.gps_obs is None:
            gps_available        = 0.0
            gps_signal_strength  = 0.0
            gps_obs_consistency  = 0.0
        else:
            gps_available       = 1.0
            gps_signal_strength = float(np.clip(bundle.gps_signal_sim, 0.0, 1.0))
            gps_obs_consistency = self._gps_consistency(bundle, history)

        # ── Depth ─────────────────────────────────────────────────────────
        depth_err  = abs(bundle.depth_obs - bundle.gt_pose[2])
        depth_consistency    = self._inv_normalize(
            self._smooth_depth_residual(bundle, history), 0.0, self._DEPTH_ERR_MAX
        )
        depth_noise_estimate = self._inv_normalize(
            depth_err, 0.0, self._DEPTH_ERR_MAX
        )

        return SensorFeatures(
            cam_brightness       = cam_brightness,
            cam_obs_consistency  = cam_obs_consistency,
            cam_noise_estimate   = cam_noise_estimate,
            imu_accel_variance   = imu_av,
            imu_gyro_variance    = imu_gv,
            imu_magnitude        = imu_mag,
            gps_available        = gps_available,
            gps_signal_strength  = gps_signal_strength,
            gps_obs_consistency  = gps_obs_consistency,
            depth_consistency    = depth_consistency,
            depth_noise_estimate = depth_noise_estimate,
        )

    # ── Private helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _normalize(val: float, lo: float, hi: float) -> float:
        """Map val into [0, 1] linearly between lo and hi."""
        return float(np.clip((val - lo) / (hi - lo + 1e-9), 0.0, 1.0))

    @staticmethod
    def _inv_normalize(val: float, lo: float, hi: float) -> float:
        """Map val into [0, 1] inverted (lower val → higher feature value)."""
        return float(np.clip(1.0 - (val - lo) / (hi - lo + 1e-9), 0.0, 1.0))

    def _cam_consistency(self, bundle: SensorBundle,
                         history: List[SensorBundle]) -> float:
        """1 - normalised std of camera observations over last 5 frames."""
        recent = [b.cam_obs for b in history[-5:]] + [bundle.cam_obs]
        if len(recent) < 2:
            return 1.0
        stacked = np.stack(recent, axis=0)
        std_mean = float(np.mean(np.std(stacked, axis=0)))
        return self._inv_normalize(std_mean, 0.0, self._CAM_STD_MAX)

    def _imu_features(self, bundle: SensorBundle,
                      history: List[SensorBundle]) -> tuple[float, float, float]:
        """Return (accel_variance, gyro_variance, accel_magnitude) in [0,1]."""
        all_imu = [b.imu for b in history[-10:]] + [bundle.imu]
        arr     = np.stack(all_imu, axis=0)   # (N, 6)

        accel_mags = np.linalg.norm(arr[:, 3:6], axis=1)
        gyro_mags  = np.linalg.norm(arr[:, 0:3], axis=1)

        accel_var = float(np.var(accel_mags))
        gyro_var  = float(np.var(gyro_mags))
        accel_mag = float(np.mean(accel_mags))

        imu_av  = self._inv_normalize(accel_var, 0.0, self._ACCEL_VAR_MAX)
        imu_gv  = self._inv_normalize(gyro_var,  0.0, self._GYRO_VAR_MAX)
        imu_mag = self._normalize(accel_mag,     0.0, self._ACCEL_MAG_MAX)
        return imu_av, imu_gv, imu_mag

    def _gps_consistency(self, bundle: SensorBundle,
                         history: List[SensorBundle]) -> float:
        """1 - normalised GPS residual vs smoothed recent trajectory."""
        valid_pos = [b.gt_pose[:3] for b in history[-5:]]
        if len(valid_pos) < 1:
            return 1.0
        smooth_pos = np.mean(valid_pos, axis=0)
        residual   = float(np.linalg.norm(bundle.gps_obs - smooth_pos))
        return self._inv_normalize(residual, 0.0, self._GPS_RESID_MAX)

    def _smooth_depth_residual(self, bundle: SensorBundle,
                               history: List[SensorBundle]) -> float:
        """Absolute difference between depth_obs and smoothed z from history."""
        recent_z = [b.gt_pose[2] for b in history[-5:]]
        if len(recent_z) < 1:
            smooth_z = bundle.gt_pose[2]
        else:
            smooth_z = float(np.mean(recent_z))
        return abs(bundle.depth_obs - smooth_z)
