# Weather-Adaptive Road Mapping for Autonomous Vehicles

**A camera-only perception pipeline that turns each frame from a forward-facing camera into tracked road users, a depth map, a weather label and a weather-adjusted collision risk.**

For every frame the pipeline:
- detects road users with **YOLO11x** and tracks them with **ByteTrack**;
- estimates depth with **Depth Anything V2**;
- classifies the weather with a fine-tuned **EfficientNet-B0**;
- projects objects onto a **bird's-eye view (BEV)** and estimates relative velocity, **time-to-collision (TTC)** and a four-level risk.

The risk thresholds widen automatically in poor weather. Everything runs in plain Python (no ROS), from a Streamlit dashboard or a command-line tool that exports an annotated video with a head-up display (HUD).

> **Final-year engineering capstone project.** The companion research paper, *"Weather-Aware Monocular Road-Scene Perception with Time-to-Collision Risk Assessment: An Implementation and Evaluation Study"*, documents the evaluation protocols in full. This README summarises the system and states which results are **measured against ground truth** and which are **estimates**.

| | |
|---|---|
| **Input** | One forward-facing RGB camera: a video file, a webcam, or a built-in synthetic stream |
| **Outputs** | Boxes with track IDs, a depth map, a weather label; in metric mode also BEV positions, distance, relative speed, TTC and risk level |
| **Interfaces** | `app.py` (Streamlit dashboard) and `run.py` (OpenCV HUD, MP4 export, per-frame CSV recorder) |
| **Hardware used** | One NVIDIA H100 80GB (MIG 3g.40gb slice) |

---

## Table of contents

1. [Overview](#1-overview)
2. [Problem statement and motivation](#2-problem-statement-and-motivation)
3. [Key features](#3-key-features)
4. [System architecture and workflow](#4-system-architecture-and-workflow)
5. [Technologies and tools](#5-technologies-and-tools)
6. [Models and their roles](#6-models-and-their-roles)
7. [The processing pipeline in detail](#7-the-processing-pipeline-in-detail)
8. [Project directory structure](#8-project-directory-structure)
9. [Installation and environment setup](#9-installation-and-environment-setup)
10. [Model weights and datasets](#10-model-weights-and-datasets)
11. [Running the project](#11-running-the-project)
12. [Evaluation and results](#12-evaluation-and-results)
13. [HUD and visualisation](#13-hud-and-visualisation)
14. [Limitations](#14-limitations)
15. [Future improvements](#15-future-improvements)
16. [Team, acknowledgements and licence](#16-team-acknowledgements-and-licence)

---

## 1. Overview

Camera-based perception gets worse in fog, rain, snow and darkness, yet most pipelines treat every frame the same, whatever the visibility. This project makes **the weather an explicit input to the risk decision**:

1. The weather classifier labels each frame as `clear`, `overcast`, `rain`, `fog`, `snow` or `night`, smoothed over about one second.
2. The label scales the TTC thresholds that define the risk levels. The CRITICAL threshold is **1.5 s in clear weather and 2.4 s in fog** (×1.60), so the same approaching object is flagged earlier when visibility is poor.
3. The same label lowers the displayed confidence of the detection and depth modules, so the UI shows how much each module should be trusted in the current conditions.

**What the system is not:**
- It is **camera-only**: no LiDAR, radar, IMU or GNSS is read.
- "Adaptive fusion" means weather-dependent weighting of two camera-derived modules (detection and depth) for display. It is **not** physical sensor fusion.
- Distances, speeds and TTC are **uncalibrated monocular estimates**, unless a real camera calibration is supplied.

## 2. Problem statement and motivation

Given a monocular video stream, the system must, for every frame:
- find the road users and keep a persistent identity for each;
- estimate each one's forward distance *Z* and lateral offset *X*;
- estimate the closing speed *c*, the time-to-collision *τ = Z / c* and a discrete risk level;
- make that risk mapping depend on the current weather and lighting.

**Why this is hard:**
- **Detection:** detectors trained mostly on clear daytime images miss or misplace objects in fog, rain, glare and darkness.
- **Depth:** monocular depth relies on texture, perspective and learned priors, all of which fade in low contrast.
- **Velocity:** velocity is a time derivative. Differencing two noisy depth estimates a fraction of a second apart amplifies the noise.
- **Fixed thresholds:** fixed TTC thresholds ignore that reaction and stopping margins are worse in poor weather.

**Aim:** a transparent, inspectable chain from pixels to a weather-adjusted risk level. Every output is honestly labelled: relative depth is never shown as metres, and uncalibrated metric outputs are marked as estimates. Every link that has ground truth is evaluated.

## 3. Key features

- **End-to-end perception:** weather → detection → tracking → depth → module confidences and weights → BEV → relative velocity → TTC → risk, all in `PerceptionPipeline.process()`.
- **Weather-adjusted risk:** six configurable multipliers widen the TTC thresholds (clear 1.00, overcast 1.05, night 1.25, rain 1.30, snow 1.50, fog 1.60).
- **Two honest depth modes:**
  - `relative` (the default) never produces metres;
  - `metric` produces metres, labelled "camera uncalibrated" unless a calibration is configured.
- **Strict mode:** `--strict` makes any model that fails to load raise an error. A research run can never silently use a heuristic fallback.
- **Two interfaces, one output:** the Streamlit dashboard and the OpenCV HUD both display the same `PipelineOutput`.
- **Annotated video export:** `run.py --output` writes an MP4 at the source frame rate. It uses **video-timeline timestamps**, so speeds stay correct however long each frame takes to process.
- **Structured run recording:** `--record-run` writes a manifest (git commit, config hash, checkpoint hashes, package versions, device), plus per-frame and per-object CSVs.
- **Validated configuration:** `config.yaml` is checked against a schema on load, and every problem is reported with its key path.
- **Regression-tested:** a 295-test pytest suite, plus golden-output checks showing the speed optimisations did not change any output.

## 4. System architecture and workflow

```mermaid
flowchart TD
    A[Video file / webcam / synthetic stream] -->|BGR frame + video-timeline timestamp| B

    subgraph P["PerceptionPipeline.process()  —  pipeline.py"]
        B[1. WeatherClassifier<br/>EfficientNet-B0 + 1 s smoothing] --> C[2. YOLODetector<br/>YOLO11x, COCO]
        C --> D[3. ByteTracker<br/>Kalman + Hungarian]
        D --> E[4. DepthEstimator<br/>Depth Anything V2 ViT-S]
        E --> F[5. ConfidenceEstimator<br/>6. AdaptiveFusionEngine<br/>display-only module weights]
        F --> G{depth mode<br/>= metric?}
        G -- yes --> H[7. BEVMapper<br/>pinhole back-projection]
        H --> I[8. RelativeVelocityEstimator]
        I --> J[9. TTC per object]
        J --> K[10. RiskEngine<br/>weather-scaled thresholds]
        G -- no --> L[distance / speed / TTC / risk = N/A]
    end

    K --> M[PipelineOutput]
    L --> M
    M --> N[app.py<br/>Streamlit dashboard]
    M --> O[run.py<br/>OpenCV HUD + MP4 export + run recorder]
```

**How the weather label flows through:**

```
weather label ─┬─► fusion.weather_modifiers   → module confidences & weights (shown in UI only)
               └─► risk.weather_multipliers   → TTC thresholds → risk level (metric mode only)
```

## 5. Technologies and tools

| Area | Technology |
|---|---|
| Language | Python 3.9–3.12 (`setup.py`: `>=3.9,<3.13`) |
| Deep learning | PyTorch, torchvision |
| Detection | Ultralytics YOLO11x (`ultralytics`) |
| Depth | Depth Anything V2 (model code vendored in `depth_anything_v2/`) |
| Weather | torchvision EfficientNet-B0, fine-tuned in this project |
| Tracking, mapping, velocity, risk | NumPy, SciPy (Hungarian assignment) |
| Vision and video I/O | OpenCV |
| Point-cloud export (optional) | Open3D (`.ply` only; BEV works without it) |
| Dashboard | Streamlit |
| Configuration | YAML plus a custom schema validator (`config_schema.py`) |
| Testing | pytest |
| Reference environment | NVIDIA NGC PyTorch 24.06 container (see [ENVIRONMENT.md](ENVIRONMENT.md)) |

## 6. Models and their roles

| Component | Implementation | Role | Status |
|---|---|---|---|
| **Object detection** | YOLO11x, official COCO weights (`weights/yolo11x.pt`) | Finds road users. Input 640 px, confidence ≥ 0.35, NMS IoU 0.45. Keeps 8 COCO classes: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign | Pretrained, used unchanged. **No detection accuracy (mAP) was measured.** |
| **Multi-object tracking** | ByteTrack-style tracker (`tracking.py`) | Persistent track IDs. A constant-velocity Kalman filter on [cx, cy, a, h]; stage 1 matches high-score boxes (≥ 0.5), stage 2 uses low-score boxes to continue tracks; lost tracks are kept for 30 frames | Algorithm, no weights. **No MOTA, IDF1 or HOTA was measured.** |
| **Depth estimation** | Depth Anything V2 ViT-S, relative checkpoint or **Metric Outdoor (Virtual KITTI 2)** checkpoint, input 518 | Dense depth. Metric mode gives metres in (0, 80] | Pretrained. Metric model evaluated on KITTI (Section 12) |
| **Weather classification** | EfficientNet-B0 (torchvision), fine-tuned on BDD100K + DAWN (`weights/efficientnet_weather.pth`) | Six classes, smoothed over time (time constant 1 s); drives the confidences and the risk thresholds | Trained here; held-out accuracy 82.3 % (Section 12) |
| **Bird's-eye-view mapping** | `mapping.py` | Median metric depth in a 5×5 window at each box's bottom-centre, back-projected with a pinhole model; forward *Z* is used as the distance | Geometry. Uses **placeholder intrinsics** (camera uncalibrated) |
| **Relative velocity (B0)** | `relative_velocity.py` | Differences the oldest and newest of the last 5 (t, X, Z) samples of each track, then EMA-smooths (α = 0.5). Valid only if 0 < Δt ≤ 2 s | Production estimator. KITTI closing-speed MAE 3.87 m/s |
| **Time-to-collision** | `ttc_calculator.py` | τ = Z / c when the closing speed c ≥ 0.15 m/s, capped at 60 s; otherwise "not closing" | Formula; no ground-truth validation |
| **Weather-adjusted risk** | `risk_engine.py` | CRITICAL / WARNING / CAUTION if τ is below the weather-scaled 1.5 / 3.0 / 5.0 s thresholds. Otherwise WARNING if Z < 2.5 m, CAUTION if Z < 5 m, else SAFE. The frame takes its worst object's level | Design rule; multipliers are hand-set, not fitted |
| **Module confidences and weights** | `fusion.py` | Weather-modulated, EMA-smoothed confidences and weights for detection and depth, plus a scene confidence | **Display only.** They do not change detections, depth, velocity, TTC or risk |

There is also an **experimental velocity estimator (KS)** in `velocity_experimental.py`: a Kalman filter combined with an image-scale cue from KLT feature tracking. It was evaluated **offline only** and is **not integrated** into the live pipeline.

## 7. The processing pipeline in detail

`PerceptionPipeline.process(frame, timestamp)` runs ten stages in order on one device.

1. **Weather (`models.py`).**
   - Resize to 224×224, normalise with ImageNet statistics, run EfficientNet-B0 and take the softmax.
   - Smooth over time: `p̄ₜ = αₜ·pₜ + (1 − αₜ)·p̄ₜ₋₁`, with `αₜ = 1 − exp(−Δt / 1 s)`. The smoothed arg-max is the weather label every later stage uses.
2. **Detection (`models.py`).** YOLO11x inference, filtered to the 8 road classes.
3. **Tracking (`tracking.py`).**
   - Two-stage ByteTrack association with Kalman prediction and Hungarian assignment on 1 − IoU.
   - Boxes that are still unmatched and below the 0.5 high-score threshold are drawn **without an ID** (grey).
4. **Depth (`models.py`).** Depth Anything V2 in relative or metric mode, at frame resolution.
5. **Module confidences and 6. weights (`fusion.py`).** Confidence = model score + weather modifier + temporal stability. The weights are EMA-smoothed and normalised. Display only.
7. **BEV mapping (`mapping.py`, metric only).** For each box: the bottom-centre pixel, the median depth in a 5×5 window, then pinhole back-projection. Intrinsics are scaled from the 1280×720 configuration to the actual frame size.
8. **Relative velocity (`relative_velocity.py`).** Per-track finite difference over the retained history, EMA-smoothed. Closing speed c = −v_z. Velocities are **relative to the moving camera** (there is no ego-motion estimate).
9. **TTC (`ttc_calculator.py`).** τ = Z / c for closing objects.
10. **Risk (`risk_engine.py`).** Weather-scaled thresholds give each object a level, and the frame takes the worst. Objects without a valid velocity (for example, on a track's first frame) get no level.

**Timestamps.** For video files `run.py` passes `t = (k − 1) / fps_video`, not wall-clock time. Velocities are therefore correct even if processing runs slower than real time.

## 8. Project directory structure

A flat layout, one module per concern. These are the main files (backup copies `*.bak` and `*.before_*` are kept but not used):

```
weather-adaptive-roadmapping/
├── README.md                     # this file
├── CAPSTONE_SUMMARY.md           # delivery summary and demo walkthrough
├── ENVIRONMENT.md                # standard vs NGC reference environment, lock file
├── requirements.txt              # supported version ranges
├── requirements-lock.txt         # exact versions of the reference environment (generated)
├── setup.py                      # pip install -e .
├── config.yaml                   # all configuration (validated on load)
│
├── run.py                        # CLI: OpenCV HUD, MP4 export (--output), run recorder (--record-run)
├── app.py                        # Streamlit dashboard
├── pipeline.py                   # PerceptionPipeline + dashboard/HUD render helpers
├── models.py                     # YOLO11x, Depth Anything V2, EfficientNet-B0 (+ trainer); fallbacks unless strict
├── tracking.py                   # ByteTrack
├── fusion.py                     # confidence estimation + weather-adaptive module weights (display)
├── mapping.py                    # BEV projection (+ optional Open3D point cloud)
├── camera.py                     # pinhole camera model
├── relative_velocity.py          # production velocity estimator (B0)
├── ttc_calculator.py             # time-to-collision
├── risk_engine.py                # weather-adjusted risk levels
├── utils.py                      # config, logging, drawing (HUD panels), video I/O, device selection
├── config_schema.py              # config validation
├── run_logging.py                # run recorder (manifest.json, frames.csv, objects.csv)
├── depth_anything_v2/            # vendored Depth Anything V2 model code
├── download.py                   # model-weight and dataset set-up helpers
├── carla_sim.py                  # CARLA bridge (present, not tested)
│
├── prepare_weather_dataset.py    # BDD100K → weather dataset
├── merge_dawn_weather.py         # adds DAWN fog/rain/snow with de-duplication
│
├── evaluate_kitti_depth.py, kitti_depth.py, depth_metrics.py, depth_methods.py         # KITTI depth evaluation
├── evaluate_kitti_velocity.py, kitti_tracking.py, kitti_velocity_gt.py, velocity_eval.py,
│   velocity_b0.py, velocity_experimental.py                                             # KITTI velocity evaluation (offline)
├── ego_motion.py, evaluate_kitti_egomotion.py                                           # experimental ego-motion (stopped)
├── task5_*.md                    # velocity evaluation protocol and results
│
├── tests.py, tests_depth.py, tests_kitti_tracking.py, tests_velocity_experimental.py,
│   tests_ego_motion.py, tests_foundation.py, tests_regression.py, tests_dashboard.py    # pytest suites
├── scripts/
│   ├── env/                      # check_env.py, generate_lock.py
│   ├── regression/               # golden-output checks
│   └── task5/                    # velocity-evaluation helpers
├── research_results/final_validation/   # validation report, data CSVs, graphs, logs, run recordings
│
├── weights/                      # model checkpoints (git-ignored)
├── data/                         # datasets and sample videos (git-ignored)
├── logs/                         # rotating log file
└── outputs/                      # videos, regression goldens, weather-training runs; runs/ and experiments/ git-ignored
```

## 9. Installation and environment setup

Two environments are supported (details in [ENVIRONMENT.md](ENVIRONMENT.md)).

| | Standard installation | NGC reference environment |
|---|---|---|
| What | Any machine with Python 3.9–3.12; packages within `requirements.txt` ranges | `nvcr.io/nvidia/pytorch:24.06-py3`, in which every result in the paper was produced |
| PyTorch | A public build you install | `2.4.0a0+f70bd71a48.nv24.6` (container build) |
| Versions | Whatever pip resolves within the ranges | Exactly `requirements-lock.txt` (Python 3.10.12, NumPy 1.26.4, ultralytics 8.4.192, …) |

### Standard installation

```bash
git clone https://github.com/tisnoork45/weather-adaptive-roadmapping.git
cd weather-adaptive-roadmapping
python3 -m venv venv && source venv/bin/activate          # Windows: venv\Scripts\Activate.ps1

# 1. PyTorch first, matching your hardware
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU
# or: pip install torch torchvision                                                 # CPU / Apple Silicon

# 2. Everything else, then the project itself
pip install -r requirements.txt
pip install -e .

# 3. Check the environment (installs nothing)
python scripts/env/check_env.py
```

### NGC reference container

PyTorch is already installed in the container. Run `pip install -r requirements-lock.txt`, then `pip install -e .`. The stock 24.06 image does **not** include `ultralytics`, Streamlit or NumPy 1.26.4; the lock file installs them.

### Adding YOLO to an existing environment without changing it

This is how the fog evaluations in Section 12 were run, inside an NGC PyTorch 26.09 container. Install the pinned detector packages into a separate folder, without touching the system packages:

```bash
T=/workspace/envs/ultralytics_8.4.192
pip install --no-deps --target "$T" ultralytics==8.4.192 ultralytics-thop==2.2.3 polars==2.0.0 polars-runtime-32==2.0.0
export PYTHONPATH=$T YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=$T/.config
```

`--no-deps` leaves the installed PyTorch and NumPy untouched. `YOLO_AUTOINSTALL=false` stops Ultralytics from installing packages at run time. To remove everything, delete the folder.

> **Always check the detector actually loaded.** Without `ultralytics`, the pipeline (in non-strict mode) logs `Failed to load YOLO11x … Falling back to synthetic detector` and draws grey boxes labelled `object`. Use `--strict` for any evaluation run.

## 10. Model weights and datasets

### Model weights

Weights are not stored in Git. Place them in `weights/`:

| File | Model | How to obtain | SHA-256 prefix |
|---|---|---|---|
| `yolo11x.pt` | YOLO11x (COCO) | `python download.py models --only yolo` | `7bc158aa…` |
| `depth_anything_v2_vits.pth` | Depth Anything V2 ViT-S, relative | `python download.py models --only depth` | `715fade1…` |
| `depth_anything_v2_metric_vkitti_vits.pth` | Depth Anything V2 ViT-S, metric (Virtual KITTI 2) | `python download.py models --only depth_metric` (hash-verified) | `9203e538…` |
| `efficientnet_weather.pth` | EfficientNet-B0 weather classifier | Trained in this project (below); no generic checkpoint is downloaded | `0bda562e…` |

If a checkpoint is missing, the pipeline uses a labelled heuristic fallback, or with `--strict` it stops with an error.

### Datasets

| Dataset | Used for | Notes |
|---|---|---|
| **BDD100K** (Kaggle mirror) + **DAWN** | Training and testing the weather classifier | Combined set `data/weather_dataset_c3000`: 17,328 images (train 15,730 / val 800 / test 798). Split by recording session, with exact and near-duplicate leakage control |
| **KITTI depth selection** (1,000 frames) | Evaluating metric depth | Stored outside the repository (CC BY-NC-SA 3.0) |
| **KITTI tracking** (training set, 21 sequences) | Offline velocity evaluation | Stored outside the repository; dev/test split by sequence parity |
| `road.mp4` (daytime, 7,249 frames, 1024×576, 23.997 fps) | Demonstration, golden regression tests, runtime benchmark | No ground truth |
| `data/sample_videos/night_1.mp4`, `night_2.mp4` (837 / 1,328 frames, 25 fps) | Night-time demonstration | No ground truth |
| `outputs/videos/fog.mp4`, `fog_2.mp4` (306 / 195 frames, 1920×1080) | Fog demonstration | No ground truth |
| nuScenes, Seeing Through Fog, CARLA | — | `download.py` set-up helpers only; **no pipeline code reads them** |

**Rebuilding the weather dataset and retraining** (the exact procedure behind the shipped checkpoint):

```bash
B=data/weather_dataset/bdd100k
python prepare_weather_dataset.py \
    --images-train $B/bdd100k/bdd100k/images/100k/train --images-val $B/bdd100k/bdd100k/images/100k/val \
    --labels-train $B/bdd100k_labels_release/bdd100k/labels --labels-val $B/bdd100k_labels_release/bdd100k/labels \
    --output data/weather_dataset_c3000 --max-per-class 3000 --max-per-class-val 150 --val-fraction-as-test 0.3 --seed 42
python merge_dawn_weather.py --dawn-images data/weather_dataset/dawn --dawn-labels data/weather_dataset/dawn \
    --dataset-root data/weather_dataset_c3000 --holdout-fraction 0.3
python models.py --data-dir data/weather_dataset_c3000 --output outputs/weather_runs/B_c3000-s42/model.pth \
    --run-dir outputs/weather_runs/B_c3000-s42 --seed 42 --epochs 20 --num-workers 8 --no-test-eval
```

**Training details:**
- Validation macro-F1 selects the best epoch (epoch 6). The test split was not read while choosing settings.
- Training and inference share one preprocessing function, and a test checks they produce identical tensors.
- `outputs/weather_runs/final_eval.py` evaluates the held-out test set exactly once; it refuses to run a second time.

## 11. Running the project

All commands run from the repository root.

**Streamlit dashboard:**
```bash
streamlit run app.py                            # relative depth (default)
streamlit run app.py -- --depth-mode metric     # adds BEV, distance, relative speed, TTC and risk
```
Open the printed URL (by default http://localhost:8501). Then choose **Input source → Video file**, and enter `road.mp4` or `data/sample_videos/night_1.mp4`.

**Command line:**
```bash
python run.py --synthetic --show                                       # no data needed
python run.py --source 0 --show                                         # webcam
python run.py --source road.mp4 --depth-mode metric --strict --show    # full metric pipeline, live window
python run.py --source road.mp4 --max-frames 240 --record-run           # structured run recording
```

**Reproducing an evaluation video** (the command form used for the fog videos):
```bash
python run.py --source outputs/videos/fog.mp4 --depth-mode metric --strict --record-run \
              --output outputs/videos/fog_output_final.mp4
```

| Flag | Effect |
|---|---|
| `--source` | Video path, camera index or RTSP URL |
| `--depth-mode relative\|metric` | Overrides `config.yaml` for this run only |
| `--strict` | Fail instead of falling back to a heuristic model |
| `--output PATH` | Write the annotated MP4 (mp4v codec, at the source frame rate) |
| `--overlay-depth` | Blend the depth colour map into the video |
| `--record-run` | Write `outputs/runs/<run_id>/manifest.json`, `frames.csv` and `objects.csv` |
| `--max-frames N` | Stop after N frames |

**Tests:**
```bash
pytest tests.py tests_depth.py tests_kitti_tracking.py tests_velocity_experimental.py \
       tests_ego_motion.py tests_foundation.py tests_regression.py tests_dashboard.py -q
pytest tests_dashboard.py -q        # quick pre-demo check
```
Tests that need KITTI data, the regression goldens or a GPU skip and give the reason. The golden checks also skip when the software environment differs from the one the goldens were recorded in.

**Configuration.** Everything tunable is in `config.yaml`: camera intrinsics, model paths and thresholds, the weather tables, velocity, risk and logging. For example:

```yaml
risk:
  ttc_thresholds_s: {CRITICAL: 1.5, WARNING: 3.0, CAUTION: 5.0}   # clear-weather base
  weather_multipliers: {clear: 1.00, overcast: 1.05, rain: 1.30, fog: 1.60, snow: 1.50, night: 1.25}
```

## 12. Evaluation and results

Results fall into two kinds, kept strictly apart:
- **Measured:** evaluated against ground truth on held-out data.
- **Descriptive:** pipeline behaviour on unlabelled demonstration videos, which shows how the system behaves, not how accurate it is.

### 12.1 Measured results (ground truth available)

All of these were produced in the NGC PyTorch 24.06 reference environment.

| What | Data | Result |
|---|---|---|
| **Weather classifier** | Held-out test set, n = 798 (BDD100K + DAWN), evaluated once | **Accuracy 0.823, macro-F1 0.833.** Per-class F1: clear 0.819, rain 0.762, fog 0.911, snow 0.849, night 0.849, overcast 0.808 |
| **Metric depth** | KITTI depth selection, 1,000 frames | **AbsRel 0.132** [0.117, 0.147], RMSE 5.26 m, δ<1.25 0.806 (95 % CI from a bootstrap over drives) |
| Earlier linear relative→metres conversion (removed) | Same | AbsRel 2.50, δ<1.25 0.022, i.e. not a valid distance |
| **Production velocity B0** | KITTI tracking, test half (4,784 frames), vehicles | Closing-speed **MAE 3.87 m/s** [3.19, 4.48]; RMSE 9.54 m/s; sign accuracy 0.911 |
| Experimental velocity KS (**offline, not integrated**) | Same | MAE 1.14 m/s; paired change −69.7 % [−72.5, −65.2]; sign accuracy 0.993 |
| **End-to-end throughput** | Full `road.mp4`, H100 MIG 3g.40gb, FP32, read → process → HUD → write | Relative 14.10 → **17.24 FPS**, metric 13.36 → **17.33 FPS** after output-preserving optimisations |
| **Regression** | Golden outputs (240 frames, both modes), KITTI replay, determinism | 0 differences; 295 tests passed, 2 skipped (validation run, 2026-11-02) |

**Caveats on these numbers:**
- **Fog:** dashcam fog is **not established**. 44 of the 48 fog test images are DAWN web photos, and the model got only 1 of the 4 BDD dashcam fog images right.
- **Depth:** these are pixel-wise depth metrics, on a camera domain close to the model's training data.
- **Not measured:** no detection or tracking metrics were computed.

| Weather confusion matrix | Throughput before/after optimisation | Velocity estimators on KITTI |
|---|---|---|
| ![Weather confusion matrix](research_results/final_validation/graphs/01_weather_confusion_matrix.png) | ![FPS and latency](research_results/final_validation/graphs/04_fps_latency_comparison.png) | ![Velocity comparison](research_results/final_validation/graphs/05_velocity_estimation_comparison.png) |

The full evidence (report, data CSVs, scripts and further graphs) is in [`research_results/final_validation/`](research_results/final_validation/validation_report.md).

### 12.2 Evaluation videos (descriptive, no ground truth)

Every video was processed in full by `run.py` in metric-depth mode, with real models: no heuristic fallback was used. The exported MP4s are kept locally and are **not committed** (videos are git-ignored).

| | Clear weather | Night 1 | Night 2 | **Fog 1** | **Fog 2** |
|---|---|---|---|---|---|
| Input | `road.mp4` | `night_1.mp4` | `night_2.mp4` | `outputs/videos/fog.mp4` | `outputs/videos/fog_2.mp4` |
| Frames processed | 7,249 / 7,249 | 837 / 837 | 1,328 / 1,328 | **306 / 306** | **195 / 195** |
| Resolution, fps | 1024×576, 23.997 | 1024×576, 25 | 1024×576, 25 | 1920×1080, 59.94 | 1920×1080, 30 |
| Frames with ≥ 1 detection | 88.6 % | 100 % | 95.9 % | 100 % | 100 % |
| Detections per frame (mean) | 3.8 | 8.7 | 4.2 | 13.5 | 3.8 |
| Unique track IDs | 645 | 152 | 232 | 19 | 18 |
| Smoothed weather label | clear 84.5 %, rain 7.9 %, overcast 7.6 % | night 94.5 %, fog 5.5 % | night 87.7 %, fog 10.8 %, rain 1.5 % | **fog 100 %** | **fog 100 %** |
| CRITICAL threshold applied | 1.5–1.95 s | 1.875–2.4 s | 1.875–2.4 s | 2.4 s | 2.4 s |
| Frames whose estimated risk is CRITICAL | 36 % | 55 % | 52 % | 61 % | 61 % |
| Exported video | `output/final_capstone_demo_no_tint/CAPSTONE_FINAL_ROAD_DEMO.mp4` | `…/CAPSTONE_FINAL_NIGHT_1_DEMO.mp4` | `…/CAPSTONE_FINAL_NIGHT_2_DEMO.mp4` | `outputs/videos/fog_output_final.mp4` | `outputs/videos/fog_2_output_final.mp4` |

**Fog evaluations (2026-12-02):**
- **Models:** YOLO11x detection and ByteTrack tracking ran on CUDA in **strict mode**, and the run manifests confirm that all three networks ran without fallback. Track IDs are visible throughout.
- **Active stages:** metric depth, BEV mapping, relative velocity, TTC and weather-adjusted risk were all active on every frame. Valid velocities covered 98.9 % (fog 1) and 94.9 % (fog 2) of object-frames.
- **Weather:** fog classification was active, and every frame was labelled `fog`, so the fog multiplier (×1.60) set the thresholds: CRITICAL < 2.4 s, WARNING < 4.8 s, CAUTION < 8.0 s.
- **HUD:** the **Ego Speed "N/A" panel was removed from the video HUD** (`run.py`), because the system has no ego-motion source. All other HUD elements are unchanged.
- **Environment:** processed with **Python 3.12.3, PyTorch 2.14.0 (NGC 26.09 container), NumPy 2.1.0** and ultralytics 8.4.192 installed project-locally, **not** the original PyTorch 2.4 / NumPy 1.26 reference environment. Numbers may therefore differ slightly from what the reference environment would produce. Throughput was about 11.4 FPS at 1080p.

**Observations from the demonstration videos:**
- **Weather labels:** darkness is labelled `night`; the `fog` frames in the night clips coincide with haze and headlight glare. About 8 % of the sunny daytime video is falsely labelled `rain`.
- **Detection:** works under street lighting and in moderate fog. Detections are missed under heavy glare. Auto-rickshaws are labelled `truck`, because COCO has no such class.
- **Tracking:** holds IDs for nearby vehicles but fragments more at night.
- **Estimated distances, speeds, TTC and risk are not reliable on these videos.** Examples:
  - in fog 1, a distant truck is placed at about 8.7 m;
  - in fog 2, a car on the opposite carriageway is shown approaching at +87 km/h;
  - the high CRITICAL shares above are consistent with the velocity error measured on KITTI.

> **No accuracy, distance, speed or risk accuracy is claimed for any demonstration video.** Their distances, speeds, TTC values and risk levels are uncalibrated monocular **estimates**, not ground truth.

## 13. HUD and visualisation

### Video HUD (`run.py`)

Every value is read from the `PipelineOutput`; nothing is computed in the drawing code.

| Position | Panel | Contents |
|---|---|---|
| Top-left | **Status panel** (`utils.draw_hud`) | Weather label · FPS and latency · object count · **ROAD STATUS** (frame risk level, colour-coded; metric mode only) |
| Top-right | **Primary object card** (`pipeline.draw_primary_object_panel`) | The highest-risk tracked object: class, track ID and confidence · Distance\* · Rel. Speed\* (km/h, approaching/receding) · TTC\* · Status. The footer reads "\* estimate: metric depth; camera uncalibrated". Shows `NO TRACKED OBJECTS`, or `N/A – relative depth`, when there is nothing to show |
| Bottom-left | **Sensor status** (`utils.draw_sensor_status_panel`) | Detection and depth confidence bars · Tracking ACTIVE · BEV Map ACTIVE/INACTIVE · LiDAR / Radar / IMU **NOT CONNECTED** (stated honestly) · scene confidence |
| Bottom-right | **Risk level guide** (`utils.draw_risk_level_guide`) | CRITICAL / WARNING / CAUTION / SAFE TTC ranges, **already scaled for the current weather** |
| On objects | **Boxes** (`utils.draw_detections`) | `ID:n class score`, one colour per track ID. Grey boxes without an ID are detections not (yet) tracked |
| Optional | **Depth overlay** (`--overlay-depth`) | Depth colour map blended into the frame |

**Notes:**
- **Ego speed:** the video HUD no longer draws the "EGO SPEED N/A" panel. There is no speedometer or ego-motion input, so nothing could be shown there.
- **Panel size:** panels are drawn at a fixed pixel size, so they look smaller on 1080p video than on 1024×576 video.
- **Bird's-eye view:** the live `--show` window opens a separate BEV window in metric mode. The BEV is not written into the exported video.

### Streamlit dashboard (`app.py`)

The dashboard shows:
- the camera feed with boxes and track IDs;
- the depth map (near = dark, far = bright) with a depth and calibration card;
- a weather card with all six class probabilities;
- the adaptive module weights;
- module status (`MODEL INFERENCE` / `HEURISTIC FALLBACK` / `DISABLED`);
- the risk level guide;
- in metric mode, the BEV map;
- a detected-objects table (distance, speed, TTC and risk in metric mode);
- per-stage latencies.

**Controls and other behaviour:**
- Panels without data explain why instead of showing an empty image.
- Playback controls: Play, Pause, Resume, Stop and Restart. The **Record run** checkbox writes the same recording as `--record-run`.
- The dashboard's camera feed still shows the ego-speed indicator as "N/A". The HUD change applies to the exported video only.

## 14. Limitations

1. **Camera-only.** No LiDAR, radar, IMU or GNSS, and no physical sensor fusion. The module weights are display-only.
2. **Uncalibrated camera.** The intrinsics are placeholders (fx = fy = 1000 for 1280×720, scaled to the frame size), and camera pitch and mounting height are ignored. Distances, BEV positions, speeds and TTC on the demo videos are approximate estimates.
3. **Depth validated only on KITTI.** That is clear daytime, in a camera domain similar to the model's training data. Dark road surfaces at night get implausible metric depth.
4. **Noisy production velocity.** B0 has a KITTI MAE of 3.87 m/s, which produces frequent false CRITICAL levels. The better KS estimator exists only offline.
5. **No ego-motion.** Velocities are relative to the moving camera.
6. **No lane awareness.** Risk ignores lanes, so oncoming traffic on the other carriageway can be flagged.
7. **No detection or tracking benchmarks.** No mAP, MOTA, IDF1 or HOTA was measured.
8. **Weather classifier.** Dashcam fog performance is not established (very little dashcam fog data). False `rain` and `overcast` labels appear on sunny video, and `fog` at night under glare.
9. **Weather rule not validated.** The six multipliers and module weights are hand-set design choices, not fitted to data.
10. **Not real-time at camera rate.** About 17 FPS at 1024×576 and about 11 FPS at 1080p on one H100 MIG slice (FP32). Memory use was not measured.
11. **Environment drift.** The fog videos were made with PyTorch 2.14 / NumPy 2.1, not the reference environment. `requirements.txt` still pins `numpy<2.0` for the standard installation.
12. **Engineering.** An intermittent pytest segmentation fault, seen once (2026-11-01), is unresolved. The CARLA bridge is untested.

## 15. Future improvements

**Near term:**
- Integrate the KS velocity estimator into the live pipeline and re-run the frozen KITTI protocol through the live path.
- Evaluate YOLO11x on labelled driving data (KITTI, or BDD100K grouped by weather) and compute tracking metrics (MOTA, IDF1, HOTA).
- Calibrate the camera, use pitch and mounting height in the projection, and validate distance and TTC against a reference.
- Add lane or corridor awareness, so that oncoming traffic is not treated as a collision threat.

**Medium term:**
- Evaluate each module by weather (for example on ACDC) and build a hand-verified dashcam fog test set.
- Learn or justify the weather multipliers from stopping-distance models or labelled near-miss data.
- Night-time robustness: low-light enhancement or glare-robust detection, with measured gains.
- Real-time deployment: FP16/INT8, TensorRT export, asynchronous stages, edge-hardware benchmarks.

**Long term:**
- True camera–LiDAR–radar fusion, evaluated on multimodal datasets (nuScenes, Seeing Through Fog).
- Ego-motion estimation, giving absolute object velocities.
- Validated CARLA scenarios for controlled weather sweeps with exact ground truth.

## 16. Team, acknowledgements and licence

**Team.** This is a final-year engineering capstone project (`setup.py` lists the author as "Capstone Project Team"). Individual names and contributions are not recorded in the project documentation; the team can add them here.

**Acknowledgements.** This project builds on:
- **Ultralytics YOLO11** and the **COCO** dataset (detection weights);
- **Depth Anything V2** (relative and Virtual KITTI 2 metric checkpoints; model code vendored in `depth_anything_v2/`);
- **ByteTrack** (tracking algorithm, re-implemented here);
- **EfficientNet** and **torchvision** (weather classifier backbone);
- **BDD100K** and **DAWN** (weather training data);
- **KITTI** (depth and tracking evaluation data).

**Licence.** Provided for academic and educational purposes. Third-party models (YOLO11x, Depth Anything V2, EfficientNet) and datasets (BDD100K, DAWN, KITTI, nuScenes, Seeing Through Fog, CARLA) remain subject to their own licences. KITTI-derived data is CC BY-NC-SA 3.0 and is kept out of this repository.
