"""
src/utils.py
Shared utilities: seed setting, config loading, math helpers,
quaternion conversion, resampling, weighted statistics, alignment,
results formatting, and a coloured console logger.
"""

import numpy as np
import yaml
import random
from typing import Tuple, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix numpy and python random seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file and return as dict."""
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Quaternion math
# ─────────────────────────────────────────────────────────────────────────────

def quaternion_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert quaternion q=[w,x,y,z] to Euler angles [roll, pitch, yaw].

    Uses ZYX (yaw-pitch-roll) convention.
    roll  = arctan2(2(wx+yz), 1-2(x²+y²))
    pitch = arcsin(2(wy-zx))
    yaw   = arctan2(2(wz+xy), 1-2(y²+z²))
    """
    w, x, y, z = q
    roll  = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x**2 + y**2))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw   = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y**2 + z**2))
    return np.array([roll, pitch, yaw])


# ─────────────────────────────────────────────────────────────────────────────
# Particle filter helpers
# ─────────────────────────────────────────────────────────────────────────────

def systematic_resample(weights: np.ndarray) -> np.ndarray:
    """Systematic resampling for particle filters.

    Draws N positions uniformly spaced with a random offset on [0,1),
    then maps each to the corresponding particle index via the CDF.
    Complexity O(N); lower variance than multinomial resampling.

    Args:
        weights: (N,) normalised particle weights summing to 1.

    Returns:
        Integer indices of shape (N,) selecting particles to keep.
    """
    N = len(weights)
    positions = (np.arange(N) + np.random.uniform()) / N
    indexes = np.zeros(N, dtype=int)
    cumsum = np.cumsum(weights)
    i = j = 0
    while i < N:
        if positions[i] < cumsum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes


def weighted_covariance(
    particles: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray,
) -> np.ndarray:
    """Compute the weighted covariance of a particle cloud.

    Σ = Σ_n w_n (x_n - μ)(x_n - μ)^T

    Args:
        particles: (N, D) array of particle states.
        weights:   (N,)  non-negative weights (should sum to ~1).
        mean:      (D,)  weighted mean (pre-computed for efficiency).

    Returns:
        (D, D) weighted covariance matrix.
    """
    diff = particles - mean
    return np.einsum('n,ni,nj->ij', weights, diff, diff)


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory alignment
# ─────────────────────────────────────────────────────────────────────────────

def umeyama_alignment(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Umeyama rigid-body alignment: find R, t minimising ||P - (R @ Q.T + t).T||_F.

    Used for ATE computation: aligns the estimated trajectory Q onto the
    ground-truth trajectory P before measuring errors.

    Algorithm:
        μ_P, μ_Q  = trajectory centroids
        H         = (P-μ_P)^T (Q-μ_Q) / N   (cross-covariance)
        U, S, V^T = SVD(H)
        D         = diag(1, 1, sign(det(V U^T)))   (handles reflections)
        R         = V D U^T
        t         = μ_Q - R μ_P

    Args:
        P: (N, 3) reference (ground-truth) positions.
        Q: (N, 3) estimated positions.

    Returns:
        R: (3, 3) rotation matrix.
        t: (3,)  translation vector  such that  Q_aligned ≈ R @ Q.T + t.
    """
    mu_P = P.mean(0)
    mu_Q = Q.mean(0)
    Pc = P - mu_P
    Qc = Q - mu_Q
    H = Pc.T @ Qc / len(P)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = mu_Q - R @ mu_P
    return R, t


# ─────────────────────────────────────────────────────────────────────────────
# Results formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_results_table(results_dict: Dict[str, Dict]) -> str:
    """Format evaluation results into a fixed-width ASCII table.

    Args:
        results_dict: {method_name: {'ATE': float, 'RPE': float, 'NLL': float}}

    Returns:
        Multi-line string ready for printing.
    """
    header = f"{'Method':<28} {'ATE (m)':>10} {'RPE (m)':>10} {'NLL':>10}"
    sep    = "─" * 62
    lines  = [sep, header, sep]
    for method, metrics in results_dict.items():
        ate = f"{metrics.get('ATE', 0):.4f}"
        rpe = f"{metrics.get('RPE', 0):.4f}"
        nll = metrics.get('NLL', 'N/A')
        nll = f"{nll:.4f}" if isinstance(nll, float) else str(nll)
        lines.append(f"{method:<28} {ate:>10} {rpe:>10} {nll:>10}")
    lines.append(sep)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Coloured console logger
# ─────────────────────────────────────────────────────────────────────────────

class Logger:
    """Simple timestamped, colour-coded console logger.

    Levels:
        info    — cyan
        success — green
        warning — yellow
        error   — red
    """
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    RESET  = "\033[0m"
    BOLD   = "\033[1m"

    def _log(self, color: str, level: str, msg: str) -> None:
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"{color}{self.BOLD}[{ts}][{level}]{self.RESET}{color} {msg}{self.RESET}")

    def info(self, m: str)    -> None: self._log(self.CYAN,   "INFO   ", m)
    def success(self, m: str) -> None: self._log(self.GREEN,  "SUCCESS", m)
    def warning(self, m: str) -> None: self._log(self.YELLOW, "WARNING", m)
    def error(self, m: str)   -> None: self._log(self.RED,    "ERROR  ", m)
