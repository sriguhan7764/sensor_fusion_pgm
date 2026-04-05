"""
src/evaluator.py
Evaluation metrics (ATE, RPE, NLL) and publication-quality plots.

All plots:
- figsize=(12, 7), DPI=300
- seaborn colorblind palette
- Proper axis labels, titles, legends, tight_layout()
"""

from __future__ import annotations

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional, Any

from src.inference_engine import PoseEstimate
from src.reliability_estimator import ReliabilityScores
from src.utils import umeyama_alignment

# Use colorblind-friendly palette
sns.set_theme(style='whitegrid', palette='colorblind')
PALETTE = sns.color_palette('colorblind')


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """Computes ATE, RPE, NLL metrics and generates all result plots."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg    = config
        self.ecfg   = config['evaluation']
        self._dpi   = self.ecfg.get('plot_dpi', 300)
        self._rdir  = Path(self.ecfg.get('results_dir', 'results'))
        self._scfg  = config['sensor_simulation']

    # ─────────────────────────────────────────────────────────────────────────
    # Metrics
    # ─────────────────────────────────────────────────────────────────────────

    def compute_ate(self, estimates: List[PoseEstimate],
                    gt_poses: np.ndarray) -> float:
        """Absolute Trajectory Error after Umeyama alignment.

        1. Align estimated trajectory onto GT using Umeyama rigid-body alignment.
        2. Compute RMSE of per-frame position errors.

        Args:
            estimates : list of PoseEstimate.
            gt_poses  : (N, 7) array [px,py,pz, qw,qx,qy,qz].

        Returns:
            ATE in metres (RMSE).
        """
        est_pos = np.array([e.position for e in estimates])
        gt_pos  = gt_poses[:len(est_pos), :3]

        if len(est_pos) < 3:
            return float(np.mean(np.linalg.norm(est_pos - gt_pos, axis=1)))

        R, t = umeyama_alignment(gt_pos, est_pos)
        aligned = (R @ est_pos.T).T + t
        errors  = np.linalg.norm(aligned - gt_pos, axis=1)
        return float(np.sqrt(np.mean(errors ** 2)))

    def compute_rpe(self, estimates: List[PoseEstimate],
                    gt_poses: np.ndarray, delta: int = 1) -> float:
        """Relative Pose Error over delta-frame windows.

        RPE_i = || (p^est_{i+delta} - p^est_i) - (p^gt_{i+delta} - p^gt_i) ||

        Args:
            estimates : list of PoseEstimate.
            gt_poses  : (N, 7) array.
            delta     : frame offset for relative comparison.

        Returns:
            RPE in metres (RMSE).
        """
        est_pos = np.array([e.position for e in estimates])
        gt_pos  = gt_poses[:len(est_pos), :3]

        errors = []
        for i in range(len(est_pos) - delta):
            rel_est = est_pos[i + delta] - est_pos[i]
            rel_gt  = gt_pos[i + delta]  - gt_pos[i]
            errors.append(np.linalg.norm(rel_est - rel_gt))
        return float(np.sqrt(np.mean(np.array(errors) ** 2)))

    def compute_nll(self, estimates: List[PoseEstimate],
                    gt_poses: np.ndarray) -> float:
        """Negative log-likelihood of ground truth under estimated distribution.

        NLL_i = -log N(gt_i; est_pos_i, cov_i[:3,:3])

        Singular covariance matrices are regularised with ridge (+1e-6 * I).

        Args:
            estimates : list of PoseEstimate.
            gt_poses  : (N, 7) array.

        Returns:
            Mean NLL (lower is better).
        """
        from scipy.stats import multivariate_normal

        nlls = []
        for i, est in enumerate(estimates):
            gt_p = gt_poses[i, :3]
            cov3 = est.covariance[:3, :3] + np.eye(3) * 1e-6
            try:
                ll = multivariate_normal.logpdf(gt_p, mean=est.position, cov=cov3)
                nlls.append(-ll)
            except Exception:
                nlls.append(500.0)
        return float(np.mean(nlls))

    # ─────────────────────────────────────────────────────────────────────────
    # Plots
    # ─────────────────────────────────────────────────────────────────────────

    def plot_trajectory_topview(
        self,
        estimates_dict: Dict[str, List[PoseEstimate]],
        gt_poses: np.ndarray,
        config: Dict,
        save_path: str,
    ) -> None:
        """X-Y top-down trajectory plot.

        GT is plotted as a black dashed line.
        GPS outage window is shaded grey.
        Each method gets a distinct colorblind-safe colour.
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        gt_pos  = gt_poses[:, :3]

        # GPS outage shading (in frame-space, converted to approx index range)
        gps_s = self._scfg['gps_outage_start']
        gps_e = self._scfg['gps_outage_end']

        ax.plot(gt_pos[:, 0], gt_pos[:, 1],
                'k--', linewidth=1.5, label='Ground Truth', zorder=10)

        for idx, (method, ests) in enumerate(estimates_dict.items()):
            est_pos = np.array([e.position for e in ests])
            ax.plot(est_pos[:, 0], est_pos[:, 1],
                    color=PALETTE[idx], linewidth=1.2, label=method)

            # GPS outage marker
            ests_in_outage = [e for e in ests
                              if gps_s <= e.frame_idx < gps_e]
            if ests_in_outage:
                op = np.array([e.position for e in ests_in_outage])
                ax.plot(op[:, 0], op[:, 1], color=PALETTE[idx],
                        linewidth=2.5, linestyle=':', alpha=0.5)

        # Grey outage band (approximate x-range during outage)
        if len(gt_pos) > gps_e:
            x_min = gt_pos[gps_s:gps_e, 0].min()
            x_max = gt_pos[gps_s:gps_e, 0].max()
            ax.axvspan(x_min, x_max, alpha=0.15, color='grey',
                       label='GPS Outage Window')

        ax.set_xlabel('X Position (m)', fontsize=12)
        ax.set_ylabel('Y Position (m)', fontsize=12)
        ax.set_title('Top-View Trajectory Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_trajectory_3d(
        self,
        estimates_dict: Dict[str, List[PoseEstimate]],
        gt_poses: np.ndarray,
        save_path: str,
    ) -> None:
        """3D trajectory comparison."""
        fig = plt.figure(figsize=(12, 7))
        ax  = fig.add_subplot(111, projection='3d')
        gt_pos = gt_poses[:, :3]

        ax.plot3D(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2],
                  'k--', linewidth=1.5, label='Ground Truth')

        for idx, (method, ests) in enumerate(estimates_dict.items()):
            est_pos = np.array([e.position for e in ests])
            ax.plot3D(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2],
                      color=PALETTE[idx], linewidth=1.2, label=method)

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Trajectory Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_reliability_scores(
        self,
        reliability_history: List[ReliabilityScores],
        config: Dict,
        save_path: str,
    ) -> None:
        """4-subplot reliability-over-time plot with event shading."""
        scfg  = config['sensor_simulation']
        gps_s = scfg['gps_outage_start']
        gps_e = scfg['gps_outage_end']
        cam_s = scfg['camera_degradation_start']
        cam_e = scfg['camera_degradation_end']

        sensors = ['camera', 'imu', 'gps', 'depth']
        values  = {
            s: [getattr(r, s) for r in reliability_history]
            for s in sensors
        }
        T = range(len(reliability_history))

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        colors    = ['#E69F00', '#009E73', '#CC79A7', '#56B4E9']

        for ax, sensor, color in zip(axes, sensors, colors):
            ax.plot(T, values[sensor], color=color, linewidth=1.0, label=sensor)
            ax.axhspan(0.0, 1.0, alpha=0)   # blank base
            # GPS outage shading (red)
            if sensor == 'gps':
                ax.axvspan(gps_s, gps_e, alpha=0.25, color='red',
                           label='GPS Outage')
            # Camera degradation (yellow)
            if sensor == 'camera':
                ax.axvspan(cam_s, cam_e, alpha=0.25, color='gold',
                           label='Cam Degradation')
            ax.set_ylabel(f'{sensor.capitalize()}\nReliability', fontsize=10)
            ax.set_ylim(-0.05, 1.05)
            ax.legend(loc='upper right', fontsize=8)

        axes[-1].set_xlabel('Frame Index', fontsize=12)
        fig.suptitle('Predicted Sensor Reliability Over Time',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_uncertainty_trace(
        self,
        estimates_dict: Dict[str, List[PoseEstimate]],
        config: Dict,
        save_path: str,
    ) -> None:
        """Uncertainty (trace of position covariance) over time."""
        scfg  = config['sensor_simulation']
        gps_s = scfg['gps_outage_start']
        gps_e = scfg['gps_outage_end']

        fig, ax = plt.subplots(figsize=(12, 7))
        for idx, (method, ests) in enumerate(estimates_dict.items()):
            unc  = [e.uncertainty_norm for e in ests]
            fids = [e.frame_idx for e in ests]
            ax.plot(fids, unc, color=PALETTE[idx], linewidth=1.2, label=method)

        ax.axvspan(gps_s, gps_e, alpha=0.15, color='red', label='GPS Outage')
        ax.set_xlabel('Frame Index', fontsize=12)
        ax.set_ylabel('Uncertainty (trace of pos cov)', fontsize=12)
        ax.set_title('Position Uncertainty Over Time', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_position_error(
        self,
        estimates_dict: Dict[str, List[PoseEstimate]],
        gt_poses: np.ndarray,
        config: Dict,
        save_path: str,
    ) -> None:
        """Per-frame position error ||p_est - p_gt|| for each method."""
        scfg  = config['sensor_simulation']
        gps_s = scfg['gps_outage_start']
        gps_e = scfg['gps_outage_end']

        fig, ax = plt.subplots(figsize=(12, 7))
        for idx, (method, ests) in enumerate(estimates_dict.items()):
            n       = len(ests)
            gt_pos  = gt_poses[:n, :3]
            est_pos = np.array([e.position for e in ests])
            errors  = np.linalg.norm(est_pos - gt_pos, axis=1)
            fids    = [e.frame_idx for e in ests]
            ax.plot(fids, errors, color=PALETTE[idx], linewidth=1.0, label=method)

        ax.axvspan(gps_s, gps_e, alpha=0.15, color='red', label='GPS Outage')
        ax.set_xlabel('Frame Index', fontsize=12)
        ax.set_ylabel('Position Error (m)', fontsize=12)
        ax.set_title('Per-Frame Position Error', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_ate_bar_chart(
        self,
        results_dict: Dict[str, Dict],
        config: Dict,
        save_path: str,
    ) -> None:
        """Grouped bar chart: ATE in pre/during/post GPS outage windows."""
        windows = ['pre_outage', 'gps_outage', 'post_outage']
        w_labels= ['Pre-outage', 'GPS Outage', 'Post-outage']
        methods = list(results_dict.keys())
        n_m     = len(methods)
        x       = np.arange(len(windows))
        width   = 0.8 / n_m

        fig, ax = plt.subplots(figsize=(12, 7))
        for i, method in enumerate(methods):
            vals = [
                results_dict[method].get(w, results_dict[method].get('ATE', 0))
                for w in windows
            ]
            ax.bar(x + i * width, vals, width, label=method, color=PALETTE[i])

        ax.set_xticks(x + width * (n_m - 1) / 2)
        ax.set_xticklabels(w_labels, fontsize=11)
        ax.set_ylabel('ATE (m)', fontsize=12)
        ax.set_title('ATE by Sequence Window', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    def plot_particle_snapshots(
        self,
        pf_estimates: List[PoseEstimate],
        gt_poses: np.ndarray,
        save_path: str,
    ) -> None:
        """4-panel particle cloud snapshots at key frames."""
        n      = len(pf_estimates)
        frames = [0, min(300, n-1), min(500, n-1), n-1]
        titles = ['Frame 0 (Init)', 'Frame 300 (GPS Outage Start)',
                  'Frame 500 (GPS Outage End)', f'Frame {n-1} (Final)']

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

        for ax, fidx, title in zip(axes, frames, titles):
            est = pf_estimates[fidx]
            gt  = gt_poses[min(fidx, len(gt_poses)-1), :3]

            if est.particle_positions is not None:
                ax.scatter(est.particle_positions[:, 0],
                           est.particle_positions[:, 1],
                           s=1, alpha=0.3, c='steelblue', label='Particles')

            ax.plot(est.position[0], est.position[1],
                    'g*', markersize=12, label='Estimate', zorder=5)
            ax.plot(gt[0], gt[1],
                    'ro', markersize=8, label='Ground Truth', zorder=6)

            ax.set_title(title, fontsize=10)
            ax.set_xlabel('X (m)', fontsize=9)
            ax.set_ylabel('Y (m)', fontsize=9)
            ax.legend(fontsize=7)

        fig.suptitle('Particle Cloud Snapshots', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=self._dpi)
        plt.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Save all
    # ─────────────────────────────────────────────────────────────────────────

    def save_all(
        self,
        estimates_dict: Dict[str, List[PoseEstimate]],
        gt_poses: np.ndarray,
        reliability_list: List[ReliabilityScores],
        config: Dict,
    ) -> None:
        """Run all 7 plots and save metrics.json."""
        plots_dir   = self._rdir / 'plots'
        metrics_dir = self._rdir / 'metrics'
        plots_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        # ── Compute metrics ───────────────────────────────────────────────
        delta = self.ecfg.get('rpe_delta', 1)
        metrics: Dict[str, Dict] = {}
        for method, ests in estimates_dict.items():
            ate = self.compute_ate(ests, gt_poses)
            rpe = self.compute_rpe(ests, gt_poses, delta)
            nll = self.compute_nll(ests, gt_poses)

            # Window-specific ATE
            gps_s = self._scfg['gps_outage_start']
            gps_e = self._scfg['gps_outage_end']
            pre   = [e for e in ests if e.frame_idx < gps_s]
            dur   = [e for e in ests if gps_s <= e.frame_idx < gps_e]
            post  = [e for e in ests if e.frame_idx >= gps_e]

            metrics[method] = {
                'ATE': ate, 'RPE': rpe, 'NLL': nll,
                'pre_outage':  self.compute_ate(pre,  gt_poses) if len(pre)  > 2 else ate,
                'gps_outage':  self.compute_ate(dur,  gt_poses) if len(dur)  > 2 else ate,
                'post_outage': self.compute_ate(post, gt_poses) if len(post) > 2 else ate,
            }

        # ── Save metrics.json ─────────────────────────────────────────────
        with open(metrics_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        # ── Generate plots ────────────────────────────────────────────────
        self.plot_trajectory_topview(
            estimates_dict, gt_poses, config,
            str(plots_dir / 'trajectory_topview.png')
        )
        self.plot_trajectory_3d(
            estimates_dict, gt_poses,
            str(plots_dir / 'trajectory_3d.png')
        )
        self.plot_reliability_scores(
            reliability_list, config,
            str(plots_dir / 'reliability_scores.png')
        )
        self.plot_uncertainty_trace(
            estimates_dict, config,
            str(plots_dir / 'uncertainty_trace.png')
        )
        self.plot_position_error(
            estimates_dict, gt_poses, config,
            str(plots_dir / 'position_error.png')
        )
        self.plot_ate_bar_chart(
            metrics, config,
            str(plots_dir / 'ate_bar_chart.png')
        )

        # Particle snapshots only for methods that have particle_positions
        for method, ests in estimates_dict.items():
            if ests and ests[0].particle_positions is not None:
                self.plot_particle_snapshots(
                    ests, gt_poses,
                    str(plots_dir / f'particle_snapshots_{method}.png')
                )

        print(f"\n📊 Plots saved to: {plots_dir}")
        print(f"📊 Metrics saved to: {metrics_dir / 'metrics.json'}")
