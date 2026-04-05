"""
src/reliability_estimator.py
Trains 4 independent MLP regressors to predict per-sensor reliability in [0,1].

Reliability labels are derived from the actual sensor errors:
    label = exp(-||sensor_obs - gt|| / scale)
so that a perfect measurement → label=1.0 and a large error → label≈0.

The key innovation is that reliability scores are fed directly into the DBN
likelihood function, allowing the probabilistic model to trust/distrust
sensors without hard if/else switching.
"""

from __future__ import annotations

import numpy as np
import joblib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.data_loader import SensorBundle
from src.feature_extractor import SensorFeatures


# ─────────────────────────────────────────────────────────────────────────────
# Data structure
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ReliabilityScores:
    """Per-sensor reliability scores, all in [0, 1].

    reliability = 1.0  → sensor fully trusted  → small effective noise sigma
    reliability = 0.0  → sensor distrusted      → very large effective sigma
    """
    camera: float
    imu:    float
    gps:    float
    depth:  float


# ─────────────────────────────────────────────────────────────────────────────
# Estimator
# ─────────────────────────────────────────────────────────────────────────────

class ReliabilityEstimator:
    """Trains and runs 4 MLP regression models for per-sensor reliability.

    Each sensor has:
    - Its own feature subset (see SENSOR_FEATURE_KEYS)
    - Its own label scale (controls sensitivity of the exponential label)
    - Its own sklearn Pipeline(StandardScaler + MLPRegressor)

    Methods
    -------
    train(features_list, bundles_list)  → dict of R² scores
    predict(features)                   → ReliabilityScores
    save(path)   / load(path)
    """

    # Feature keys per sensor (must match SensorFeatures field names)
    SENSOR_FEATURE_KEYS: Dict[str, List[str]] = {
        'camera': ['cam_brightness', 'cam_obs_consistency', 'cam_noise_estimate'],
        'imu':    ['imu_accel_variance', 'imu_gyro_variance', 'imu_magnitude'],
        'gps':    ['gps_available', 'gps_signal_strength', 'gps_obs_consistency'],
        'depth':  ['depth_consistency', 'depth_noise_estimate'],
    }

    def __init__(self, config: Dict[str, Any]) -> None:
        rcfg   = config['reliability_model']
        layers = tuple(rcfg['hidden_layers'])
        act    = rcfg['activation']
        iters  = rcfg['max_iter']
        rstate = rcfg['random_state']
        self._scales = rcfg['label_scales']   # {camera:0.3, imu:0.5, gps:1.0, depth:0.3}

        # Build one pipeline per sensor
        self._models: Dict[str, Pipeline] = {}
        for sensor in self.SENSOR_FEATURE_KEYS:
            mlp = MLPRegressor(
                hidden_layer_sizes   = layers,
                activation           = act,
                solver               = 'adam',
                max_iter             = iters,
                random_state         = rstate,
                early_stopping       = True,
                validation_fraction  = 0.1,
                n_iter_no_change     = 20,
            )
            self._models[sensor] = Pipeline([
                ('scaler', StandardScaler()),
                ('mlp',    mlp),
            ])

    # ── Training ────────────────────────────────────────────────────────────

    def train(self,
              features_list: List[SensorFeatures],
              bundles_list:  List[SensorBundle]) -> Dict[str, float]:
        """Train all 4 models and return R² scores per sensor.

        Label generation
        ----------------
        For positional sensors (camera, gps, depth):
            error = ||sensor_obs - gt_pos||
            label = exp(-error / scale)
        For IMU:
            error = ||imu[3:6] * approx_dt - gt_velocity|| (approximation)
            label = exp(-error / scale)
        GPS outage frames always get label = 0.0.

        Args:
            features_list: list of SensorFeatures (one per frame).
            bundles_list:  list of SensorBundles  (one per frame).

        Returns:
            {sensor_name: R²_score}
        """
        labels = self._generate_labels(bundles_list)
        r2_scores: Dict[str, float] = {}

        for sensor, feat_keys in self.SENSOR_FEATURE_KEYS.items():
            X = self._extract_X(features_list, feat_keys)
            y = np.array(labels[sensor], dtype=float)
            y = np.clip(y, 0.0, 1.0)

            self._models[sensor].fit(X, y)
            y_pred = self._models[sensor].predict(X)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1.0 - ss_res / (ss_tot + 1e-12)
            r2_scores[sensor] = float(r2)

        return r2_scores

    # ── Prediction ──────────────────────────────────────────────────────────

    def predict(self, features: SensorFeatures) -> ReliabilityScores:
        """Predict reliability for all 4 sensors given one SensorFeatures object.

        Args:
            features: SensorFeatures for the current frame.

        Returns:
            ReliabilityScores with all values clipped to [0, 1].
        """
        scores: Dict[str, float] = {}
        for sensor, feat_keys in self.SENSOR_FEATURE_KEYS.items():
            X = self._extract_X([features], feat_keys)
            val = float(self._models[sensor].predict(X)[0])
            scores[sensor] = float(np.clip(val, 0.0, 1.0))
        return ReliabilityScores(**scores)

    def predict_batch(self, features_list: List[SensorFeatures]) -> List[ReliabilityScores]:
        """Batch predict reliability for a list of SensorFeatures."""
        results: Dict[str, np.ndarray] = {}
        for sensor, feat_keys in self.SENSOR_FEATURE_KEYS.items():
            X    = self._extract_X(features_list, feat_keys)
            preds = np.clip(self._models[sensor].predict(X), 0.0, 1.0)
            results[sensor] = preds

        return [
            ReliabilityScores(
                camera = float(results['camera'][i]),
                imu    = float(results['imu'][i]),
                gps    = float(results['gps'][i]),
                depth  = float(results['depth'][i]),
            )
            for i in range(len(features_list))
        ]

    # ── Persistence ─────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save all 4 pipelines to a single joblib file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._models, path)

    def load(self, path: str) -> None:
        """Load all 4 pipelines from a joblib file."""
        self._models = joblib.load(path)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _generate_labels(self, bundles: List[SensorBundle]) -> Dict[str, List[float]]:
        """Generate reliability labels for all sensors across all frames.

        label = exp(-error / scale)  where error = ||sensor_obs - gt||.
        GPS outage → label = 0.0.
        """
        labels: Dict[str, List[float]] = {s: [] for s in self.SENSOR_FEATURE_KEYS}
        dt_approx = 0.02  # approximate dt between sub-sampled frames (5 Hz-ish)

        for b in bundles:
            gt_pos = b.gt_pose[:3]

            # Camera
            cam_err   = float(np.linalg.norm(b.cam_obs - gt_pos))
            cam_label = float(np.exp(-cam_err / self._scales['camera']))
            labels['camera'].append(cam_label)

            # IMU — compare integrated velocity approximation to gt velocity
            imu_vel_approx = b.imu[3:6] * dt_approx
            imu_err   = float(np.linalg.norm(imu_vel_approx - b.gt_velocity))
            imu_label = float(np.exp(-imu_err / self._scales['imu']))
            labels['imu'].append(imu_label)

            # GPS — 0.0 during outage
            if b.gps_obs is None:
                labels['gps'].append(0.0)
            else:
                gps_err   = float(np.linalg.norm(b.gps_obs - gt_pos))
                gps_label = float(np.exp(-gps_err / self._scales['gps']))
                labels['gps'].append(gps_label)

            # Depth
            depth_err   = abs(b.depth_obs - gt_pos[2])
            depth_label = float(np.exp(-depth_err / self._scales['depth']))
            labels['depth'].append(depth_label)

        return labels

    @staticmethod
    def _extract_X(features_list: List[SensorFeatures],
                   feat_keys: List[str]) -> np.ndarray:
        """Convert a list of SensorFeatures to a (N, D) numpy array."""
        rows = [[getattr(f, k) for k in feat_keys] for f in features_list]
        return np.array(rows, dtype=float)
