"""
src/data_loader.py
Loads EuRoC IMU + ground-truth CSVs, synchronises by timestamp,
sub-samples, and simulates noisy sensor observations (camera, GPS, depth).

The EuRoCLoader returns a list of SensorBundle objects ready for the
feature extractor and particle filter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SensorBundle:
    """Container for one synchronised time-step of all sensor data.

    Fields
    ------
    timestamp         : absolute time in seconds
    frame_idx         : index after sub-sampling
    imu               : [wx, wy, wz, ax, ay, az] — real IMU measurement
    gt_pose           : [px, py, pz, qw, qx, qy, qz] — ground-truth pose
    gt_velocity       : [vx, vy, vz] — ground-truth velocity
    gps_obs           : [px, py, pz] + Gaussian noise, or None during outage
    cam_obs           : [px, py, pz] + brightness-scaled noise
    depth_obs         : scalar depth (gt z + noise)
    cam_brightness_sim: simulated brightness in [0, 1]
    gps_signal_sim    : 1.0 when healthy, 0.0 during outage
    cam_noise_applied : actual std used for camera noise
    gps_noise_applied : actual std used for GPS noise (0.0 during outage)
    """
    timestamp          : float
    frame_idx          : int
    imu                : np.ndarray           # shape (6,)
    gt_pose            : np.ndarray           # shape (7,)
    gt_velocity        : np.ndarray           # shape (3,)
    gps_obs            : Optional[np.ndarray] # shape (3,) or None
    cam_obs            : np.ndarray           # shape (3,)
    depth_obs          : float
    cam_brightness_sim : float
    gps_signal_sim     : float
    cam_noise_applied  : float
    gps_noise_applied  : float


# ─────────────────────────────────────────────────────────────────────────────
# EuRoC Loader
# ─────────────────────────────────────────────────────────────────────────────

class EuRoCLoader:
    """Loads and simulates the full EuRoC MAV dataset pipeline.

    Steps performed
    ---------------
    1. Read imu0_data.csv and groundtruth_data.csv.
    2. Strip whitespace from column names; rename first col to 'timestamp'.
    3. Convert nanosecond timestamps to seconds.
    4. Synchronise by nearest-neighbour timestamp matching (≤ 10 ms tolerance).
    5. Sub-sample every `subsample_rate` synchronised frames.
    6. Simulate camera, GPS, depth observations with realistic noise models.
    7. Apply GPS outage window and camera degradation window.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg    = config
        self.dcfg   = config['data']
        self.scfg   = config['sensor_simulation']
        self._rng   = np.random.default_rng(42)

    # ── Public API ─────────────────────────────────────────────────────────

    def load(self) -> List[SensorBundle]:
        """Load CSVs, synchronise, simulate sensors, return SensorBundle list."""
        base = Path(self.dcfg['base_path']) / self.dcfg['sequence']
        imu_path = base / self.dcfg['imu_file']
        gt_path  = base / self.dcfg['groundtruth_file']

        imu_df = self._read_csv(imu_path)
        gt_df  = self._read_csv(gt_path)

        synced = self._synchronise(imu_df, gt_df)
        step   = self.dcfg['subsample_rate']
        synced = synced.iloc[::step].reset_index(drop=True)

        bundles = []
        for idx, row in synced.iterrows():
            b = self._make_bundle(row, idx)
            bundles.append(b)

        return bundles

    @staticmethod
    def get_info(bundles: List[SensorBundle]) -> None:
        """Print descriptive statistics for a list of SensorBundles."""
        n = len(bundles)
        gps_valid = sum(1 for b in bundles if b.gps_obs is not None)
        pos = np.array([b.gt_pose[:3] for b in bundles])
        print(f"  Frames          : {n}")
        print(f"  GPS available   : {gps_valid} / {n}")
        print(f"  Duration (s)    : {bundles[-1].timestamp - bundles[0].timestamp:.2f}")
        print(f"  GT pos range X  : [{pos[:,0].min():.3f}, {pos[:,0].max():.3f}] m")
        print(f"  GT pos range Y  : [{pos[:,1].min():.3f}, {pos[:,1].max():.3f}] m")
        print(f"  GT pos range Z  : [{pos[:,2].min():.3f}, {pos[:,2].max():.3f}] m")

    # ── Private helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        """Read a CSV, strip column-name whitespace, rename first col to 'timestamp',
        and convert nanosecond timestamps to seconds."""
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        df.rename(columns={df.columns[0]: 'timestamp'}, inplace=True)
        df['timestamp'] = df['timestamp'] / 1e9
        return df

    @staticmethod
    def _synchronise(imu_df: pd.DataFrame, gt_df: pd.DataFrame,
                     tol: float = 0.01) -> pd.DataFrame:
        """Nearest-neighbour timestamp synchronisation with ≤ tol s tolerance.

        For each ground-truth row finds the closest IMU row and merges them.
        Rows without a match within `tol` seconds are dropped.

        Returns merged DataFrame indexed 0..N-1.
        """
        imu_ts = imu_df['timestamp'].values
        rows   = []
        for _, gt_row in gt_df.iterrows():
            ts  = gt_row['timestamp']
            idx = int(np.argmin(np.abs(imu_ts - ts)))
            if abs(imu_ts[idx] - ts) <= tol:
                imu_row = imu_df.iloc[idx]
                merged  = pd.concat([
                    gt_row.rename(lambda c: f'gt_{c}' if c != 'timestamp' else c),
                    imu_row.drop('timestamp').rename(lambda c: f'imu_{c}'),
                ])
                rows.append(merged)

        return pd.DataFrame(rows).reset_index(drop=True)

    def _make_bundle(self, row: pd.Series, frame_idx: int) -> SensorBundle:
        """Construct one SensorBundle from a merged data row."""
        ts = float(row['timestamp'])

        # ── Ground truth ──────────────────────────────────────────────────
        # Columns after synchronisation are prefixed 'gt_' for GT fields.
        # Support both EuRoC column naming variants.
        def _gt(suffix: str) -> float:
            for col in [f'gt_{suffix}', suffix]:
                if col in row.index:
                    return float(row[col])
            return 0.0

        px = _gt('p_RS_R_x [m]')
        py = _gt('p_RS_R_y [m]')
        pz = _gt('p_RS_R_z [m]')
        qw = _gt('q_RS_w []')
        qx = _gt('q_RS_x []')
        qy = _gt('q_RS_y []')
        qz = _gt('q_RS_z []')
        vx = _gt('v_RS_R_x [m s^-1]')
        vy = _gt('v_RS_R_y [m s^-1]')
        vz = _gt('v_RS_R_z [m s^-1]')

        gt_pos = np.array([px, py, pz])
        gt_pose = np.array([px, py, pz, qw, qx, qy, qz])
        gt_vel  = np.array([vx, vy, vz])

        # ── IMU ───────────────────────────────────────────────────────────
        def _imu(suffix: str) -> float:
            for col in [f'imu_{suffix}', suffix]:
                if col in row.index:
                    return float(row[col])
            return 0.0

        wx_ = _imu('w_RS_S_x [rad s^-1]')
        wy_ = _imu('w_RS_S_y [rad s^-1]')
        wz_ = _imu('w_RS_S_z [rad s^-1]')
        ax_ = _imu('a_RS_S_x [m s^-2]')
        ay_ = _imu('a_RS_S_y [m s^-2]')
        az_ = _imu('a_RS_S_z [m s^-2]')
        imu = np.array([wx_, wy_, wz_, ax_, ay_, az_])

        # ── Camera simulation ─────────────────────────────────────────────
        # Brightness oscillates sinusoidally; degrades in outage window.
        cam_std_base = self.scfg['camera_base_std']
        deg_start    = self.scfg['camera_degradation_start']
        deg_end      = self.scfg['camera_degradation_end']

        brightness = 0.5 + 0.3 * np.sin(2 * np.pi * frame_idx / 200.0)
        in_cam_deg = deg_start <= frame_idx < deg_end
        if in_cam_deg:
            brightness *= 0.2
        brightness = float(np.clip(brightness, 0.01, 1.0))

        cam_std = cam_std_base / (brightness + 0.1)
        cam_obs = gt_pos + self._rng.normal(0.0, cam_std, 3)

        # ── GPS simulation ────────────────────────────────────────────────
        gps_std_base  = self.scfg['gps_base_std']
        gps_out_start = self.scfg['gps_outage_start']
        gps_out_end   = self.scfg['gps_outage_end']

        in_gps_outage = gps_out_start <= frame_idx < gps_out_end
        if in_gps_outage:
            gps_obs          = None
            gps_signal_sim   = 0.0
            gps_noise_applied = 0.0
        else:
            gps_std           = gps_std_base * (1.0 + 0.3 * float(self._rng.random()))
            gps_obs           = gt_pos + self._rng.normal(0.0, gps_std, 3)
            gps_signal_sim    = 1.0
            gps_noise_applied = gps_std

        # ── Depth simulation ──────────────────────────────────────────────
        depth_std_base = self.scfg['depth_base_std']
        depth_std      = depth_std_base * (1.0 + 0.1 * abs(gt_pos[2]))
        depth_obs      = float(gt_pos[2] + self._rng.normal(0.0, depth_std))

        return SensorBundle(
            timestamp          = ts,
            frame_idx          = frame_idx,
            imu                = imu,
            gt_pose            = gt_pose,
            gt_velocity        = gt_vel,
            gps_obs            = gps_obs,
            cam_obs            = cam_obs,
            depth_obs          = depth_obs,
            cam_brightness_sim = brightness,
            gps_signal_sim     = gps_signal_sim,
            cam_noise_applied  = cam_std,
            gps_noise_applied  = gps_noise_applied,
        )
