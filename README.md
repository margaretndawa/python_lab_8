# Computer vision: real-time marker tracking

Academic computer vision project using Python, OpenCV and NumPy. The goal is to locate a reference image in a live webcam feed and estimate its position.

## Implementation

- ORB keypoint and descriptor extraction.
- Brute-force Hamming-distance matching.
- RANSAC homography estimation and perspective transformation of marker corners.
- Marker centre estimation, visual annotation and central-zone detection.
- An additional experiment overlays an image at the tracked marker's centre.

## Files

- `opencv.py`: webcam marker tracking and zone detection.
- `opencv_extra.py`: marker tracking with an image overlay.

## Setup and limitations

Install Python 3, OpenCV and NumPy:

```sh
python -m pip install opencv-python numpy
```

A webcam and a graphical desktop are required. The scripts currently reference local assets under `images/` that are not included at the expected paths: `variant-3.jpg`, `variant-3.jpeg` and `fly64.png`. Supply suitable reference/overlay images at those paths (or adjust the paths) before running `python opencv.py` or `python opencv_extra.py`. Escape closes the camera window.

This is coursework, not a validated production tracker. Automated tests and measured tracking accuracy are not currently documented.
