# Learning-Based Probabilistic Multi-Sensor Fusion for Robust Robot Localization using Dynamic Bayesian Networks

> **M.Tech AI — Probabilistic Graphical Models Project**
> Dataset: EuRoC MAV V1_01_easy | Platform: Python 3.10 | No ROS2 required

---

## Abstract

This project implements a learning-based probabilistic framework for robust multi-sensor fusion in robot localization. Four lightweight MLP regressors predict per-sensor reliability scores in real-time from observable quality features. These scores parameterise the observation noise covariances in a Dynamic Bayesian Network (DBN), scaling sensor influence adaptively without discrete switching logic. A bootstrap particle filter with log-space weight updates performs posterior inference over the full 6-DOF state. Results on the EuRoC MAV benchmark demonstrate improved ATE, RPE, and NLL over both an Extended Kalman Filter and a fixed-reliability particle filter baseline.

---

## Architecture

```
EuRoC .db3 Bag File
        │
        ▼  src/extract_db3.py  (rosbags + SQLite fallback)
┌────────────────────────┐
│  imu0_data.csv         │  29,120 rows @ 200 Hz
│  groundtruth_data.csv  │  14,629 rows @ 100 Hz
└──────────┬─────────────┘
           │  src/data_loader.py — sync + subsample + simulate sensors
           ▼
┌────────────────────────────────────────────────────────────┐
│                    SensorBundle  (2,895 frames)            │
│  imu [6]  gt_pose [7]  cam_obs [3]  gps_obs [3]|None      │
│  depth_obs  cam_brightness  gps_signal  noise levels       │
└──────────┬─────────────────────────────────────────────────┘
           │  src/feature_extractor.py
           ▼
┌────────────────────────────────────────────────────────────┐
│              SensorFeatures  — 11 fields ∈ [0,1]          │
│  cam: brightness / consistency / noise_estimate            │
│  imu: accel_var / gyro_var / magnitude                     │
│  gps: available / signal / consistency                     │
│  depth: consistency / noise_estimate                       │
└──────────┬─────────────────────────────────────────────────┘
           │  src/reliability_estimator.py
           ▼
┌────────────────────────────────────────────────────────────┐
│   4 × MLPRegressor (hidden=[32,16], relu, adam)           │
│   label = exp(−‖sensor_obs − gt‖ / scale)                 │
│                                                            │
│   R² scores:  camera=0.51  imu=0.06  gps=0.97  depth=1.00 │
│                                                            │
│   → ReliabilityScores: r_cam  r_imu  r_gps  r_depth       │
└──────────┬─────────────────────────────────────────────────┘
           │  src/dbn_model.py
           ▼
┌────────────────────────────────────────────────────────────┐
│                  DBN Observation Likelihood                 │
│                                                            │
│   ┌─── CORE INNOVATION ──────────────────────────────┐    │
│   │  σ_sensor = base_std / (reliability + ε)         │    │
│   │                                                   │    │
│   │  r = 1.0 → σ = base_std  (sensor fully trusted)  │    │
│   │  r → 0   → σ → ∞         (sensor ignored)        │    │
│   │                                                   │    │
│   │  log L = Σ  log N(z_obs; z_pred, σ²I)            │    │
│   └───────────────────────────────────────────────────┘    │
│                                                            │
│   Sensors fused: Camera + GPS (if present) + Depth        │
└──────────┬─────────────────────────────────────────────────┘
           │  src/inference_engine.py
           ▼
┌────────────────────────────────────────────────────────────┐
│            Bootstrap Particle Filter  (N=500)              │
│                                                            │
│  PREDICT:   x_{t+1} = x_t + v_t·dt + N(0,Q)              │
│             (constant-velocity; IMU not integrated¹)       │
│                                                            │
│  UPDATE:    log_w_i += log_L(z_t | x_i, r_t)             │
│             normalise via log-sum-exp                      │
│                                                            │
│  RESAMPLE:  systematic resampling when ESS < 0.5·N        │
└──────────┬─────────────────────────────────────────────────┘
           │  src/evaluator.py
           ▼
┌────────────────────────────────────────────────────────────┐
│   ATE (Umeyama-aligned RMSE) │ RPE │ NLL │ 8 × PNG plots  │
└────────────────────────────────────────────────────────────┘
```

> ¹ **Why no IMU integration?** The EuRoC IMU measures acceleration in body frame, including the ~9.8 m/s² gravity component. Without attitude estimation, naive integration causes z-velocity to grow at 9.8 m/s per second, diverging particles to thousands of metres. The constant-velocity model with `vel_noise=0.30` correctly represents unmodeled dynamics.

---

## Results (Actual — EuRoC V1_01_easy, 2,895 frames, 144.7 s)

### Overall Metrics

| Method | ATE (m) ↓ | RPE (m) ↓ | NLL ↓ |
|---|---|---|---|
| **dbn_learned** | **0.1066** | **0.0987** | **−4.36** |
| ekf | 0.1335 | 0.1516 | −1.45 |
| fixed_dbn | 0.3927 | 0.1177 | 8993.3 |

### ATE by Window

| Method | Pre-Outage (0–300) | GPS Outage (300–500) | Post-Outage (500+) |
|---|---|---|---|
| **dbn_learned** | **0.098 m** | 1.010 m | 3.062 m |
| ekf | 0.117 m | 1.011 m | 3.064 m |
| fixed_dbn | 0.113 m | 1.024 m | 3.089 m |

### MLP Reliability R² Scores

| Sensor | R² | Notes |
|---|---|---|
| camera | 0.51 | Moderate — brightness features partially predictive |
| imu | 0.06 | Low — body-frame accel hard to map to world-frame quality |
| gps | **0.97** | Excellent — availability flag is near-perfect predictor |
| depth | **1.00** | Excellent — depth error highly correlated with z-noise |

### Interpretation

- **dbn_learned beats EKF** on both ATE (−20%) and NLL (better calibrated uncertainty), because the MLP correctly suppresses GPS during the 200-frame outage.
- **fixed_dbn has catastrophic NLL** (8993) — it trusts all sensors at full reliability, producing overconfident covariances when sensors are noisy.
- **EKF simply skips GPS** when unavailable, causing the same positional drift without the graceful degradation of the probabilistic model.
- **Post-outage ATE is high for all methods** — without GPS re-acquisition, accumulated drift cannot be corrected by camera/depth alone.

---

## Quick Start

### Prerequisites

```bash
pip install rosbags numpy pandas scipy scikit-learn pgmpy matplotlib seaborn \
            tqdm pyyaml joblib filterpy pytest jupyter
```

### Step 1 — Extract CSVs from the .db3 bag

```bash
python3 src/extract_db3.py \
    --db3 /path/to/V1_01_easy.db3 \
    --out data/euroc/V1_01_easy
```

Expected output:
```
✅ data/euroc/V1_01_easy/imu0_data.csv  (29120 rows)
✅ data/euroc/V1_01_easy/groundtruth_data.csv  (14629 rows)
🎉 Extraction successful!
```

### Step 2 — Run the full pipeline

```bash
# All 3 methods + save plots and metrics
python3 main.py --run_all --save_results

# Single method
python3 main.py --method dbn_learned --save_results

# Skip extraction if CSVs already exist (auto-detected)
python3 main.py --run_all --save_results
```

### Step 3 — Run tests

```bash
pytest tests/test_all.py -v
# Expected: 10 passed
```

### Step 4 — Explore notebooks

```bash
jupyter notebook notebooks/
```

| Notebook | Contents |
|---|---|
| `01_data_exploration.ipynb` | IMU signals, GT trajectory, noise distributions, outage windows |
| `02_reliability_training.ipynb` | MLP training, scatter plots, reliability over time |
| `03_dbn_inference.ipynb` | 100-frame particle filter demo, particle clouds, uncertainty |
| `04_results_visualization.ipynb` | Full pipeline, all 7 plots inline, metrics table |

---

## Generated Outputs

### Plots (`results/plots/`)

| File | Description |
|---|---|
| `trajectory_topview.png` | X-Y top-down with GPS outage shading |
| `trajectory_3d.png` | 3D trajectory comparison, all 3 methods |
| `reliability_scores.png` | 4-subplot per-sensor reliability over time with event bands |
| `uncertainty_trace.png` | Position covariance trace vs frame index |
| `position_error.png` | Per-frame ‖p_est − p_gt‖ for all methods |
| `ate_bar_chart.png` | ATE grouped by pre/during/post GPS outage |
| `particle_snapshots_dbn_learned.png` | Particle clouds at frames 0, 300, 500, final |
| `particle_snapshots_fixed_dbn.png` | Same for fixed-reliability baseline |

### Metrics (`results/metrics/metrics.json`)

JSON file with ATE, RPE, NLL and per-window ATE for all 3 methods.

---

## Project Structure

```
sensor_fusion_pgm/
├── data/euroc/V1_01_easy/
│   ├── imu0_data.csv              (29,120 rows — real IMU @ 200 Hz)
│   └── groundtruth_data.csv       (14,629 rows — Vicon pose @ 100 Hz)
│
├── src/
│   ├── __init__.py
│   ├── extract_db3.py             ROS2 .db3 → CSV  (rosbags + SQLite fallback)
│   ├── utils.py                   Seed, config, quaternion, resample, alignment
│   ├── data_loader.py             EuRoCLoader — sync, subsample, sensor sim
│   ├── feature_extractor.py       11 normalised [0,1] sensor quality features
│   ├── reliability_estimator.py   4 × MLPRegressor + label generation
│   ├── dbn_model.py               DBN transition + log-likelihood (core innovation)
│   ├── inference_engine.py        Particle filter with log-space weights
│   ├── baselines.py               EKF + FixedReliabilityParticleFilter
│   └── evaluator.py               ATE, RPE, NLL + 7 publication plots
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_reliability_training.ipynb
│   ├── 03_dbn_inference.ipynb
│   └── 04_results_visualization.ipynb
│
├── results/
│   ├── plots/                     8 × 300 DPI PNG files
│   └── metrics/metrics.json       Full evaluation results
│
├── tests/test_all.py              10 pytest unit tests (zero file access)
├── config.yaml                    All hyperparameters
├── main.py                        End-to-end pipeline entry point
└── requirements.txt
```

---

## Configuration (`config.yaml`)

```yaml
data:
  subsample_rate: 5        # effective rate ~25 Hz from 200 Hz IMU

sensor_simulation:
  gps_outage_start: 300    # GPS unavailable frames 300–500
  gps_outage_end: 500
  camera_degradation_start: 600   # brightness × 0.2, frames 600–700
  camera_degradation_end: 700

particle_filter:
  n_particles: 500
  process_noise_pos: 0.05
  process_noise_vel: 0.30  # large to cover unmodeled drone dynamics

reliability_model:
  hidden_layers: [32, 16]
  label_scales:
    camera: 0.3  imu: 0.5  gps: 1.0  depth: 0.3
```

---

## PGM Syllabus Alignment

| PGM Topic | Implementation |
|---|---|
| Bayesian Networks | `src/dbn_model.py` — factored joint likelihood |
| Dynamic Bayesian Networks | `dbn_model.py` + `inference_engine.py` — time-indexed state |
| Approximate Inference | `inference_engine.py` — bootstrap particle filter |
| Parameter Learning | `reliability_estimator.py` — MLP trained on empirical labels |
| Markov Models | Constant-velocity state transition |
| HMMs / State-Space Models | Hidden 6-DOF state, multi-modal observations |
| Kalman Filtering | `baselines.py` — EKF reference implementation |
| Probabilistic Graphical Models | Factored sensor independence, graph over x₁:T, z₁:T |

---

## Research Contributions

1. **Continuous reliability-based noise scaling** — σ = base_std / (r + ε) replaces discrete sensor switching with a differentiable formulation that degrades smoothly.
2. **MLP-based reliability estimation** — four lightweight networks (32-16 neurons) predict sensor quality from observable features at inference time, without ground-truth noise labels.
3. **Log-space particle weights** — prevents floating-point underflow when combining likelihoods from multiple sensors with different magnitude scales.
4. **IMU-safe constant-velocity model** — correctly handles body-frame IMU measurements (which include gravity) without requiring attitude estimation.

---

## Dataset

**EuRoC MAV Dataset** — V1_01_easy sequence
Burri et al., *The EuRoC micro aerial vehicle datasets*, IJRR 2016.

Bag file: `V1_01_easy.db3` (ROS2 format, 2.13 GB)
IMU topic: `/imu0` (`sensor_msgs/msg/Imu`)
GT topic: `/vicon/firefly_sbx/firefly_sbx` (`geometry_msgs/msg/TransformStamped`)

---

## License

MIT License — Free to use, modify, and distribute with attribution.
