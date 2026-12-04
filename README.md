# Weather-Adaptive Road Mapping for Autonomous Vehicles

A camera-based perception system designed to improve road-scene understanding and risk assessment under varying weather and lighting conditions. The system integrates object detection, depth estimation, weather classification, multi-object tracking and weather-adaptive risk analysis using a single forward-facing camera.

## Overview

The project processes video frames to detect and track road users, estimate their distance and relative velocity, calculate Time-to-Collision (TTC), and assess potential driving risks.

Weather conditions are explicitly incorporated into risk assessment. TTC thresholds are adjusted according to the detected weather, allowing the system to apply more cautious risk levels in challenging conditions such as fog, rain and snow.

## Key Features

- **Object Detection:** YOLO11x detects vehicles, pedestrians and other road objects.
- **Depth Estimation:** Depth Anything V2 estimates scene depth in relative or metric mode.
- **Weather Classification:** EfficientNet-B0 classifies six conditions: clear, overcast, rain, fog, snow and night.
- **Object Tracking:** ByteTrack-style tracking maintains object identities across frames.
- **Relative Velocity Estimation:** Estimates the relative speed of tracked objects.
- **Time-to-Collision (TTC):** Calculates potential collision time using estimated distance and closing speed.
- **Weather-Adaptive Risk Assessment:** Adjusts risk thresholds according to environmental conditions.
- **Bird's-Eye View (BEV):** Projects road-scene information into a top-down representation.

## System Architecture

The processing pipeline follows these stages:

1. Video input from a forward-facing camera.
2. Weather classification and environmental analysis.
3. Object detection using YOLO11x.
4. Multi-object tracking using ByteTrack.
5. Monocular depth estimation using Depth Anything V2.
6. Relative velocity and TTC calculation.
7. Weather-adjusted risk assessment.
8. Visualization through an annotated video HUD.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, TorchVision |
| Object Detection | YOLO11x |
| Depth Estimation | Depth Anything V2 |
| Weather Classification | EfficientNet-B0 |
| Object Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy, SciPy |
| Dashboard | Streamlit |
| GPU Acceleration | CUDA |

## Video Output

The system generates annotated videos containing:

- Weather classification, FPS, latency and road-risk status.
- Detected objects with bounding boxes, class labels and tracking IDs.
- Nearest high-risk object information, including estimated distance, relative speed and TTC.
- Sensor status and model confidence indicators.
- Weather-adjusted risk-level visualization.

The exported video includes the perception and risk-assessment HUD without the ego-speed N/A panel.

## Testing and Evaluation

The system has been tested on video sequences representing:

| Condition | Test Videos |
|---|---|
| Clear daytime | road.mp4 |
| Night | night_1.mp4, night_2.mp4 |
| Fog | fog.mp4, fog_2.mp4 |

Additional model evaluation was performed using held-out weather images and KITTI data for depth and velocity assessment.

- Weather classification accuracy: **82.3%** on 798 held-out images.
- KITTI closing-speed error: **3.87 m/s**.

*Video demonstrations do not contain ground-truth annotations and are used to evaluate system behaviour rather than establish detection or tracking accuracy.*

## Running the Project

Install dependencies:

```bash
pip install -r requirements-lock.txt
```

Run the pipeline on a video:

```bash
python run.py --source path/to/video.mp4 --depth-mode metric --strict --output outputs/videos/output.mp4
```

Optional run recording:

```bash
python run.py --source path/to/video.mp4 --depth-mode metric --strict --record-run --output outputs/videos/output.mp4
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py -- --depth-mode metric
```

**Note:** Metric depth mode is required for distance, relative velocity, TTC and risk calculations. Strict mode prevents silent fallback to heuristic models when a required model fails to load.

## Limitations

- The system relies on a monocular camera and does not integrate LiDAR, radar or IMU data.
- Camera calibration is not available, so distance, velocity and TTC values are approximate.
- Relative velocity estimates can be noisy, resulting in occasional false risk alerts.
- Lane awareness and reliable identification of oncoming traffic are not implemented.
- Rain and snow have been evaluated in weather-classification images but not in video demonstrations.
- Real-time performance depends on GPU availability and video resolution.

## Future Scope

- Improve distance and velocity estimation through camera calibration.
- Integrate LiDAR, radar and additional sensor information.
- Improve lane detection and oncoming-traffic awareness.
- Enhance robustness and real-time performance under challenging environmental conditions.

## License

Developed for academic and educational purposes. Third-party models and datasets remain subject to their respective licenses.

## Contributors

- **Tisnoor Kaur**
- **Darshpreet Singh**
- **Yogita**
- **Samia Sharif**
