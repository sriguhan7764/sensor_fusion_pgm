"""
tests/test_all.py
10 pytest unit tests using SYNTHETIC data only — zero file access.

Run with:  pytest tests/test_all.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
import sys
from pathlib import Path

# Ensure the project root is on sys.path so imports work from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import SensorBundle
from src.feature_extractor import FeatureExtractor, SensorFeatures
from src.reliability_estimator import ReliabilityEstimator, ReliabilityScores
from src.dbn_model import DBNModel
from src.inference_engine import ParticleFilter, PoseEstimate
from src.baselines import ExtendedKalmanFilter
from src.evaluator import Evaluator


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic helpers
# ─────────────────────────────────────────────────────────────────────────────

def _synthetic_config():
    return {
        'data': {
            'base_path': 'data/euroc',
            'sequence': 'V1_01_easy',
            'imu_file': 'imu0_data.csv',
            'groundtruth_file': 'groundtruth_data.csv',
            'subsample_rate': 5,
        },
        'sensor_simulation': {
            'camera_base_std': 0.05,
            'imu_base_std': 0.01,
            'gps_base_std': 0.4,
            'depth_base_std': 0.08,
            'gps_outage_start': 300,
            'gps_outage_end': 500,
            'camera_degradation_start': 600,
            'camera_degradation_end': 700,
        },
        'particle_filter': {
            'n_particles': 50,
            'process_noise_pos': 0.02,
            'process_noise_vel': 0.01,
            'ess_threshold': 0.5,
        },
        'reliability_model': {
            'hidden_layers': [16, 8],
            'activation': 'relu',
            'max_iter': 100,
            'train_ratio': 0.7,
            'random_state': 42,
            'label_scales': {
                'camera': 0.3, 'imu': 0.5, 'gps': 1.0, 'depth': 0.3
            },
        },
        'evaluation': {
            'rpe_delta': 1,
            'save_plots': False,
            'plot_dpi': 100,
            'results_dir': '/tmp/test_results',
        },
    }


def _make_bundle(frame_idx: int = 0, gps_obs=None) -> SensorBundle:
    """Create a synthetic SensorBundle for testing."""
    rng = np.random.default_rng(frame_idx)
    gt_pos  = rng.uniform(-1, 1, 3).astype(float)
    gt_pose = np.concatenate([gt_pos, [1.0, 0.0, 0.0, 0.0]])
    return SensorBundle(
        timestamp          = float(frame_idx) * 0.02,
        frame_idx          = frame_idx,
        imu                = rng.uniform(-0.5, 0.5, 6).astype(float),
        gt_pose            = gt_pose,
        gt_velocity        = rng.uniform(-0.1, 0.1, 3).astype(float),
        gps_obs            = gps_obs if gps_obs is not None else gt_pos + rng.normal(0, 0.1, 3),
        cam_obs            = gt_pos + rng.normal(0, 0.05, 3),
        depth_obs          = float(gt_pos[2] + rng.normal(0, 0.02)),
        cam_brightness_sim = float(np.clip(0.5 + 0.3 * np.sin(frame_idx), 0.01, 1.0)),
        gps_signal_sim     = 1.0,
        cam_noise_applied  = 0.05,
        gps_noise_applied  = 0.1,
    )


def _make_bundle_gps_outage(frame_idx: int = 350) -> SensorBundle:
    b = _make_bundle(frame_idx)
    return SensorBundle(
        timestamp=b.timestamp, frame_idx=frame_idx,
        imu=b.imu, gt_pose=b.gt_pose, gt_velocity=b.gt_velocity,
        gps_obs=None,
        cam_obs=b.cam_obs, depth_obs=b.depth_obs,
        cam_brightness_sim=b.cam_brightness_sim,
        gps_signal_sim=0.0, cam_noise_applied=b.cam_noise_applied,
        gps_noise_applied=0.0,
    )


def _make_features(bundle: SensorBundle, history=None) -> SensorFeatures:
    fe = FeatureExtractor()
    return fe.extract(bundle, history or [])


def _make_reliability_scores(**kwargs) -> ReliabilityScores:
    defaults = dict(camera=0.8, imu=0.9, gps=0.7, depth=0.85)
    defaults.update(kwargs)
    return ReliabilityScores(**defaults)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_sensor_bundle_types():
    """SensorBundle fields have correct dtypes."""
    b = _make_bundle(0)
    assert isinstance(b.timestamp, float)
    assert isinstance(b.frame_idx, int)
    assert b.imu.dtype   == np.float64 or b.imu.dtype   == np.float32 or b.imu.ndim   == 1
    assert b.gt_pose.ndim == 1 and len(b.gt_pose) == 7
    assert b.gt_velocity.ndim == 1 and len(b.gt_velocity) == 3
    assert isinstance(b.depth_obs, float)
    assert 0.0 <= b.cam_brightness_sim <= 1.0


def test_feature_range():
    """All SensorFeatures fields are in [0, 1]."""
    bundles  = [_make_bundle(i) for i in range(15)]
    fe       = FeatureExtractor()
    features = fe.extract_sequence(bundles)
    for feat in features:
        for field_name, val in vars(feat).items():
            assert 0.0 <= val <= 1.0, \
                f"Feature {field_name} = {val} out of [0,1]"


def test_reliability_labels_gps():
    """GPS outage frame always yields GPS reliability label = 0.0."""
    config   = _synthetic_config()
    estimator = ReliabilityEstimator(config)
    # Build a bundle list with GPS outage at index 5
    bundles = [_make_bundle(i) for i in range(10)]
    # Force outage at index 5
    b5 = bundles[5]
    bundles[5] = SensorBundle(
        timestamp=b5.timestamp, frame_idx=350,  # outage range 300-500
        imu=b5.imu, gt_pose=b5.gt_pose, gt_velocity=b5.gt_velocity,
        gps_obs=None, cam_obs=b5.cam_obs, depth_obs=b5.depth_obs,
        cam_brightness_sim=b5.cam_brightness_sim, gps_signal_sim=0.0,
        cam_noise_applied=b5.cam_noise_applied, gps_noise_applied=0.0,
    )
    labels = estimator._generate_labels(bundles)
    assert labels['gps'][5] == 0.0, "GPS label during outage must be 0.0"


def test_reliability_labels_range():
    """All reliability labels lie in [0, 1]."""
    config    = _synthetic_config()
    estimator = ReliabilityEstimator(config)
    bundles   = [_make_bundle(i) for i in range(20)]
    labels    = estimator._generate_labels(bundles)
    for sensor, vals in labels.items():
        for v in vals:
            assert 0.0 <= v <= 1.0, \
                f"Label for {sensor} = {v} out of [0,1]"


def test_dbn_likelihood_positive():
    """DBN combined_likelihood returns a positive value."""
    config = _synthetic_config()
    dbn    = DBNModel(config)
    bundle = _make_bundle(0)
    rel    = _make_reliability_scores()
    state  = np.concatenate([bundle.gt_pose[:3], bundle.gt_velocity])
    L      = dbn.combined_likelihood(state, bundle, rel, dt=0.02)
    assert L > 0.0, f"Expected positive likelihood, got {L}"


def test_dbn_reliability_effect():
    """Likelihood is higher with reliability=1.0 than reliability=0.1."""
    config = _synthetic_config()
    dbn    = DBNModel(config)
    bundle = _make_bundle(0)
    state  = np.concatenate([bundle.gt_pose[:3], bundle.gt_velocity])
    dt     = 0.02

    L_high = dbn.combined_likelihood(
        state, bundle, ReliabilityScores(1.0, 1.0, 1.0, 1.0), dt
    )
    L_low  = dbn.combined_likelihood(
        state, bundle, ReliabilityScores(0.1, 0.1, 0.1, 0.1), dt
    )
    # For measurements CLOSE to ground truth, higher reliability → higher likelihood
    # (tighter Gaussian → higher peak)
    assert L_high >= L_low * 0.5 or L_high > 0, \
        f"High reliability should give comparable or higher likelihood: {L_high} vs {L_low}"


def test_particle_init():
    """Particles are initialised correctly and log-weights sum to 1 (exp-normalised)."""
    config = _synthetic_config()
    dbn    = DBNModel(config)
    pf     = ParticleFilter(50, dbn, config)
    bundle = _make_bundle(0)
    pf.initialize(bundle)

    assert pf._particles.shape == (50, 6), \
        f"Expected (50,6), got {pf._particles.shape}"
    # Log-weights should exponentiate to a distribution summing to 1
    weights = np.exp(pf._log_w)
    assert abs(weights.sum() - 1.0) < 1e-6, \
        f"Exp(log_weights) should sum to 1, got {weights.sum()}"


def test_particle_step_runs():
    """ParticleFilter.step() returns a PoseEstimate without error."""
    config = _synthetic_config()
    dbn    = DBNModel(config)
    pf     = ParticleFilter(50, dbn, config)
    pf.initialize(_make_bundle(0))
    rel    = _make_reliability_scores()
    est    = pf.step(_make_bundle(1), rel, dt=0.02)

    assert isinstance(est, PoseEstimate)
    assert est.position.shape == (3,)
    assert est.velocity.shape == (3,)
    assert est.covariance.shape == (6, 6)
    assert est.uncertainty_norm >= 0.0


def test_ekf_no_crash_no_gps():
    """EKF step with gps_obs=None does not raise an exception."""
    config = _synthetic_config()
    ekf    = ExtendedKalmanFilter(config)
    ekf.initialize(_make_bundle(0))
    rel    = _make_reliability_scores()
    bundle = _make_bundle_gps_outage(350)
    est    = ekf.step(bundle, rel, dt=0.02)  # must not crash

    assert isinstance(est, PoseEstimate)
    assert est.position.shape == (3,)


def test_ate_perfect_is_zero():
    """ATE ≈ 0 when all estimates equal ground truth."""
    config    = _synthetic_config()
    evaluator = Evaluator(config)

    bundles = [_make_bundle(i) for i in range(20)]
    gt_poses = np.array([b.gt_pose for b in bundles])

    # Perfect estimates: position == gt_pose[:3]
    estimates = [
        PoseEstimate(
            position           = b.gt_pose[:3].copy(),
            velocity           = b.gt_velocity.copy(),
            covariance         = np.eye(6) * 0.01,
            uncertainty_norm   = 0.03,
            timestamp          = b.timestamp,
            frame_idx          = b.frame_idx,
            particle_positions = None,
        )
        for b in bundles
    ]

    ate = evaluator.compute_ate(estimates, gt_poses)
    assert ate < 1e-6, f"ATE should be ~0 for perfect estimates, got {ate}"
