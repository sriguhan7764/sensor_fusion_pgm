"""
main.py
End-to-end pipeline for Learning-Based Probabilistic Multi-Sensor Fusion.

Pipeline stages:
  0. Extract CSVs from .db3 (if --db3 passed or CSVs missing)
  1. Load config
  2. Load EuRoC data + simulate sensors
  3. Extract sensor quality features
  4. Train MLP reliability estimators
  5. Predict reliability for all frames
  6. Run selected method(s): dbn_learned | ekf | fixed_dbn
  7. Compute ATE, RPE, NLL
  8. Print results table
  9. Save plots + metrics.json (if --save_results)

Usage
-----
  python main.py --run_all --save_results
  python main.py --db3 /path/to/V1_01_easy.db3 --run_all --save_results
  python main.py --method ekf
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Dict

import numpy as np
from tqdm import tqdm

# Project imports
from src.utils import load_config, set_seed, format_results_table, Logger
from src.data_loader import EuRoCLoader
from src.feature_extractor import FeatureExtractor
from src.reliability_estimator import ReliabilityEstimator, ReliabilityScores
from src.dbn_model import DBNModel
from src.inference_engine import ParticleFilter, PoseEstimate
from src.baselines import ExtendedKalmanFilter, FixedReliabilityParticleFilter
from src.evaluator import Evaluator

log = Logger()

BANNER = "═" * 60


def banner(title: str) -> None:
    print(f"\n{BANNER}")
    print(f"  {title}")
    print(BANNER)


# ─────────────────────────────────────────────────────────────────────────────
# Step 0: CSV extraction
# ─────────────────────────────────────────────────────────────────────────────

def maybe_extract(db3_path: str | None, config: dict) -> None:
    """Run extract_db3.py if the CSVs do not already exist."""
    dcfg    = config['data']
    seq_dir = Path(dcfg['base_path']) / dcfg['sequence']
    imu_p   = seq_dir / dcfg['imu_file']
    gt_p    = seq_dir / dcfg['groundtruth_file']

    if imu_p.exists() and gt_p.exists():
        log.info(f"CSVs already exist — skipping extraction.")
        return

    if db3_path is None:
        log.error("CSVs not found and --db3 not provided. Extraction skipped.")
        log.warning("Run:  python src/extract_db3.py --db3 <path>")
        sys.exit(1)

    log.info(f"Extracting CSVs from: {db3_path}")
    result = subprocess.run(
        [sys.executable, 'src/extract_db3.py',
         '--db3', db3_path,
         '--out', str(seq_dir)],
        capture_output=False
    )
    if result.returncode != 0:
        log.error("Extraction failed. Check error messages above.")
        sys.exit(1)

    if not imu_p.exists() or not gt_p.exists():
        log.error("CSVs still missing after extraction. Aborting.")
        sys.exit(1)

    log.success("Extraction complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data(config: dict):
    banner("STEP 2 — Loading EuRoC data")
    loader  = EuRoCLoader(config)
    bundles = loader.load()
    log.success(f"Loaded {len(bundles)} frames.")
    EuRoCLoader.get_info(bundles)
    return bundles


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(bundles, config):
    banner("STEP 3 — Extracting sensor quality features")
    fe       = FeatureExtractor()
    features = fe.extract_sequence(bundles)
    log.success(f"Extracted features for {len(features)} frames.")
    return features


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Train reliability estimator
# ─────────────────────────────────────────────────────────────────────────────

def train_reliability(features, bundles, config):
    banner("STEP 4 — Training MLP reliability estimators")
    estimator = ReliabilityEstimator(config)
    r2_scores = estimator.train(features, bundles)
    for sensor, r2 in r2_scores.items():
        log.info(f"  {sensor:>10}: R² = {r2:.4f}")
    log.success("Training complete.")
    return estimator


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Predict reliability
# ─────────────────────────────────────────────────────────────────────────────

def predict_reliability(estimator, features, config):
    banner("STEP 5 — Predicting reliability scores")
    rel_list = estimator.predict_batch(features)
    log.success(f"Predicted reliability for {len(rel_list)} frames.")
    return rel_list


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Run a method
# ─────────────────────────────────────────────────────────────────────────────

def run_method(method_name: str, bundles, reliability_list: List[ReliabilityScores],
               config: dict, n_particles: int) -> List[PoseEstimate]:
    """Initialise and run one estimation method across all frames."""
    dbn = DBNModel(config)

    if method_name == 'dbn_learned':
        model = ParticleFilter(n_particles, dbn, config)
    elif method_name == 'fixed_dbn':
        model = FixedReliabilityParticleFilter(n_particles, dbn, config)
    elif method_name == 'ekf':
        model = ExtendedKalmanFilter(config)
    else:
        raise ValueError(f"Unknown method: {method_name}")

    model.initialize(bundles[0])
    estimates: List[PoseEstimate] = []

    prev_ts = bundles[0].timestamp
    for i, bundle in enumerate(tqdm(bundles[1:], desc=f"  {method_name}", ncols=70)):
        dt = bundle.timestamp - prev_ts
        if dt <= 0:
            dt = 1.0 / 200.0   # fallback 200 Hz
        prev_ts = bundle.timestamp

        rel = reliability_list[i + 1]
        est = model.step(bundle, rel, dt)
        estimates.append(est)

    return estimates


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Learning-Based Probabilistic Multi-Sensor Fusion'
    )
    parser.add_argument('--db3',          type=str,  default=None,
                        help='Path to V1_01_easy.db3 (triggers extraction if CSVs missing)')
    parser.add_argument('--extract',      action='store_true',
                        help='Run extraction step only, then exit')
    parser.add_argument('--config',       type=str,  default='config.yaml',
                        help='Path to config.yaml')
    parser.add_argument('--sequence',     type=str,  default=None,
                        help='Override data.sequence in config')
    parser.add_argument('--method',       type=str,  default='dbn_learned',
                        choices=['dbn_learned', 'ekf', 'fixed_dbn'],
                        help='Single method to run (ignored if --run_all)')
    parser.add_argument('--run_all',      action='store_true',
                        help='Run all 3 methods and compare')
    parser.add_argument('--n_particles',  type=int,  default=None,
                        help='Override particle count from config')
    parser.add_argument('--save_results', action='store_true',
                        help='Save plots and metrics.json')
    parser.add_argument('--no_plots',     action='store_true',
                        help='Skip all plotting')
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)

    # ── Step 1: Config ──────────────────────────────────────────────────────
    banner("STEP 1 — Loading configuration")
    config = load_config(args.config)
    if args.sequence:
        config['data']['sequence'] = args.sequence
    if args.n_particles:
        config['particle_filter']['n_particles'] = args.n_particles
    n_particles = config['particle_filter']['n_particles']
    log.success(f"Config loaded. Sequence: {config['data']['sequence']}")

    # ── Step 0: Extract ─────────────────────────────────────────────────────
    banner("STEP 0 — Checking / extracting CSVs")
    maybe_extract(args.db3, config)

    if args.extract:
        log.success("Extraction-only mode. Done.")
        return

    # ── Steps 2–5 ───────────────────────────────────────────────────────────
    bundles          = load_data(config)
    features         = extract_features(bundles, config)
    estimator        = train_reliability(features, bundles, config)
    reliability_list = predict_reliability(estimator, features, config)

    # Ground-truth poses array  (N, 7)
    gt_poses = np.array([b.gt_pose for b in bundles])

    # ── Step 6: Run methods ──────────────────────────────────────────────────
    banner("STEP 6 — Running estimation methods")
    methods_to_run = ['dbn_learned', 'ekf', 'fixed_dbn'] if args.run_all else [args.method]

    all_estimates: Dict[str, List[PoseEstimate]] = {}
    for method in methods_to_run:
        log.info(f"Running {method} ...")
        all_estimates[method] = run_method(
            method, bundles, reliability_list, config, n_particles
        )

    # Align GT to number of estimates (first frame is init, not estimated)
    gt_eval = gt_poses[1:]

    # ── Step 7: Evaluate ─────────────────────────────────────────────────────
    banner("STEP 7 — Computing metrics")
    evaluator = Evaluator(config)
    results: Dict[str, Dict] = {}
    delta = config['evaluation']['rpe_delta']

    for method, ests in all_estimates.items():
        n   = len(ests)
        ate = evaluator.compute_ate(ests, gt_eval)
        rpe = evaluator.compute_rpe(ests, gt_eval, delta)
        nll = evaluator.compute_nll(ests, gt_eval)
        results[method] = {'ATE': ate, 'RPE': rpe, 'NLL': nll}
        log.info(f"  {method}: ATE={ate:.4f}m  RPE={rpe:.4f}m  NLL={nll:.4f}")

    # ── Step 8: Print table ───────────────────────────────────────────────────
    banner("STEP 8 — Results")
    print(format_results_table(results))

    # ── Step 9: Save ─────────────────────────────────────────────────────────
    if args.save_results and not args.no_plots:
        banner("STEP 9 — Saving plots and metrics")
        # Use reliability from the learned model for plotting
        evaluator.save_all(all_estimates, gt_eval, reliability_list, config)

    elapsed = time.time() - t_start
    log.success(f"Pipeline complete in {elapsed:.1f}s")


if __name__ == '__main__':
    main()
