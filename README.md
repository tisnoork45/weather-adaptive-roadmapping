# Weather-Adaptive Road Mapping for Autonomous Vehicles

A computer vision-based system that helps autonomous vehicles understand road conditions and identify potential driving risks under different weather and lighting conditions.

## Overview

The system uses a forward-facing camera to analyze road scenes and adapt its perception according to environmental conditions such as clear weather, fog, and night.

It combines object detection, depth estimation, weather classification, and object tracking to provide road-scene information and risk assessment.

## Key Features

- **Object Detection:** Detects vehicles, pedestrians, and other road objects using YOLO11x.
- **Depth Estimation:** Estimates the distance of detected objects using Depth Anything V2.
- **Weather Classification:** Identifies environmental conditions such as clear weather, fog, and night.
- **Object Tracking:** Tracks detected objects across video frames.
- **Relative Velocity:** Estimates the relative speed of tracked objects.
- **Time-to-Collision (TTC):** Estimates potential collision time.
- **Risk Assessment:** Evaluates road risk using weather-adjusted thresholds.
- **Bird's-Eye View (BEV):** Provides a top-down representation of the road scene.

## System Pipeline

1. Video input from a forward-facing camera.
2. Weather classification.
3. Object detection.
4. Object tracking.
5. Monocular depth estimation.
6. Relative velocity and TTC estimation.
7. Weather-adaptive risk assessment.
8. Visualization of results through an annotated video HUD.

## Technologies Used

- Python
- PyTorch
- OpenCV
- YOLO11x
- Depth Anything V2
- EfficientNet
- ByteTrack
- NumPy
- CUDA

## Project Structure

```text
Weather-Adaptive-Road-Mapping/
│
├── models/
├── outputs/
│   ├── videos/
│   └── runs/
├── weights/
├── research_paper_package/
├── config.yaml
├── run.py
├── pipeline.py
├── requirements-lock.txt
├── ENVIRONMENT.md
└── README.md
```

## Running the Project

Install the required dependencies:

```bash
pip install -r requirements-lock.txt
```

Run the pipeline on a video:

```bash
python run.py --source path/to/video.mp4 --depth-mode metric --strict --output output.mp4
```

## Demo

The project has been tested on video sequences representing:

- Clear weather
- Night conditions
- Foggy conditions

The output videos display detected and tracked objects, estimated distances, relative velocity, TTC, weather information, and road-risk levels.

## Limitations

- Monocular depth estimation provides approximate distance measurements.
- Relative velocity and TTC estimates depend on tracking and depth accuracy.
- Performance can vary with lighting, weather, camera conditions, and video resolution.
- Metric depth accuracy depends on camera calibration and compatibility with the training setup.

## Future Scope

- Improve distance and velocity estimation through camera calibration.
- Enhance performance in challenging weather conditions.
- Integrate additional sensor information.
- Optimize the pipeline for real-time autonomous driving applications.

## License

Developed for academic and educational purposes. Third-party models and datasets remain subject to their respective licenses.

