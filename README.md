# Classical Lane Detection

A classical computer vision pipeline for detecting road lane boundaries and estimating approximate lane direction from video using OpenCV.

## Demo Result

![Lane Detection Result](assets/final_result.jpg)

## Overview

This project detects left and right lane boundaries from road video using traditional computer vision techniques.

Instead of using a deep learning model, the system relies on color information, edge features, geometric constraints, and temporal information between consecutive video frames.

The final output includes:

- Raw Hough line segments
- Estimated left and right lane boundaries
- Detected lane region
- Approximate image-space lane direction

## Pipeline

```text
Input Video Frame
        ↓
HSV Color Filtering
        ↓
White / Yellow Lane Mask
        ↓
Morphological Processing
        ↓
Gaussian Blur
        ↓
Canny Edge Detection
        ↓
Region of Interest
        ↓
Probabilistic Hough Transform
        ↓
Candidate Line Segments
        ↓
Slope and Position Filtering
        ↓
Left / Right Lane Classification
        ↓
Length-Weighted Averaging
        ↓
Lane Line Reconstruction
        ↓
Temporal Smoothing
        ↓
Lane Area and Direction Visualization
```

## Method

### 1. HSV Color Filtering

The input video frame is first converted from BGR color space to HSV color space.

HSV makes it easier to separate lane markings according to their visual characteristics.

White lane markings are identified mainly by:

- Low saturation
- High brightness

Yellow lane markings are identified using a predefined hue range.

The white and yellow masks are then combined into a single binary mask containing likely lane-marking pixels.

### 2. Morphological Processing

Morphological closing is applied to the binary lane mask.

This helps reconnect small gaps caused by:

- Worn lane markings
- Shadows
- Reflections
- Imperfect color thresholding

A dilation operation is then applied to slightly enlarge the detected lane structures and improve continuity.

### 3. Gaussian Blur

A Gaussian blur is applied before edge detection.

This suppresses small image noise and isolated pixels that could otherwise generate unnecessary edges.

The implementation uses a 5 × 5 Gaussian kernel.

### 4. Canny Edge Detection

Canny edge detection is applied to the filtered lane mask.

The current implementation uses:

```text
Lower threshold: 30
Upper threshold: 100
```

This step converts detected lane regions into edge structures that can later be analyzed using the Hough Transform.

### 5. Region of Interest

Only a trapezoidal region in front of the camera is kept for further processing.

This region approximates the road surface where lane boundaries are expected to appear.

Restricting the search region removes many irrelevant features such as:

- Buildings
- Vehicles outside the lane area
- Trees
- Sky
- Roadside structures

The ROI coordinates are defined relative to the image width and height so that the region scales with different video resolutions.

### 6. Probabilistic Hough Transform

The Probabilistic Hough Transform is used to convert edge pixels into candidate line segments.

The current parameters are approximately:

```text
rho = 1 pixel
theta = 1 degree
threshold = 25
minLineLength = 20 pixels
maxLineGap = 160 pixels
```

Each detected segment is represented by two endpoints:

```text
(x1, y1)
(x2, y2)
```

These raw Hough segments are not treated as final lane boundaries.

Additional geometric filtering is required.

### 7. Line Representation

Each detected segment is represented using the straight-line equation:

```text
y = mx + b
```

where:

```text
m = slope
b = y-intercept
```

The slope and intercept are calculated using linear fitting.

Representing segments in this form makes it easier to compare, filter, classify, and combine multiple detected line segments.

### 8. Slope Filtering

Nearly horizontal segments are removed because they are unlikely to represent lane boundaries.

Extremely steep segments are also rejected.

The current implementation keeps segments within an approximate slope range:

```text
0.25 <= |slope| <= 4.0
```

This removes many structures caused by:

- Road textures
- Shadows
- Vehicle edges
- Horizontal markings
- Vertical roadside objects

### 9. Left and Right Lane Classification

The slope alone is not enough to determine whether a detected segment belongs to the left or right lane.

For each candidate line, the algorithm estimates where the line would intersect the bottom of the image.

Starting from:

```text
y = mx + b
```

and setting:

```text
y = image height
```

the bottom intersection is calculated as:

```text
x_bottom = (height - b) / m
```

The classification then combines:

- Slope direction
- Spatial position

Negative-slope segments located toward the left side of the image are treated as left-lane candidates.

Positive-slope segments located toward the right side of the image are treated as right-lane candidates.

### 10. Length-Weighted Lane Fitting

Multiple Hough segments may correspond to the same physical lane boundary.

Instead of treating every detected segment equally, the algorithm calculates a weighted average of their slope and intercept values.

The segment length is used as the weight.

Longer segments generally provide stronger geometric evidence and therefore receive larger weights.

The weight is capped to prevent a single extremely long segment from dominating the final result.

The final output of this step is:

```text
One averaged left-lane model
One averaged right-lane model
```

### 11. Lane Line Reconstruction

The averaged slope and intercept values represent an infinite mathematical line.

To draw the lane boundary on the image, two vertical positions are selected:

```text
Bottom of the image
Upper boundary of the region of interest
```

Using:

```text
y = mx + b
```

the corresponding horizontal coordinate is calculated as:

```text
x = (y - b) / m
```

This produces two endpoints for each fitted lane boundary.

### 12. Temporal Smoothing

Lane detection can fluctuate slightly between consecutive video frames.

To reduce visual jitter, the current lane estimate is combined with the estimate from the previous frame.

The smoothing equation is:

```text
L_t = alpha * L_(t-1) + (1 - alpha) * L_hat_t
```

where:

```text
L_t       = final lane estimate for the current frame
L_(t-1)   = lane estimate from the previous frame
L_hat_t   = raw lane estimate from the current frame
alpha     = smoothing factor
```

The current implementation uses:

```text
alpha = 0.75
```

This means the previous frame contributes 75% of the smoothed result, while the new detection contributes 25%.

If a lane boundary is temporarily not detected, the previous valid estimate is reused.

### 13. Lane Area Visualization

When both left and right lane boundaries are available, the four lane endpoints form a quadrilateral.

This region is filled and blended with the original video frame.

The visualization therefore shows the approximate detected lane corridor between the two lane boundaries.

### 14. Lane Direction Estimation

The midpoint between the left and right lane boundaries is calculated at two locations:

- Near the bottom of the image
- Near the upper part of the detected lane region

The vector connecting these two midpoint locations provides an approximate representation of lane direction in image space.

The direction angle is calculated using:

```text
angle = atan2(horizontal displacement, forward displacement)
```

A direction close to:

```text
0 degrees
```

indicates that the detected lane is approximately aligned with the forward image direction.

Positive and negative values represent horizontal deviation toward opposite sides of the image.

This value is an image-space estimate and should not be interpreted as an accurate real-world vehicle yaw angle.

Camera calibration and perspective transformation would be required for accurate world-coordinate orientation estimation.

## Visualization

The output video uses the following colors:

```text
Blue  - valid raw Hough line segments
Green - fitted lane boundaries and detected lane region
Red   - estimated lane direction
```

## Project Structure

```text
classical-lane-detection/
│
├── assets/
│
├── demo/
│   └── lane_detection_demo.mp4
│
├── results/
│   └── lane_output_improved.mp4
│
├── lane_detection_video.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

The main dependencies are:

```text
OpenCV
NumPy
```

## Usage

Run the lane detection pipeline using:

```bash
python lane_detection_video.py --input demo/lane_detection_demo.mp4 --output results/lane_output_improved.mp4
```

The program reads the input video frame by frame, applies the lane-detection pipeline, and saves the processed output video.

## Technologies

- Python
- OpenCV
- NumPy
- Classical Computer Vision
- Image Processing
- HSV Color Segmentation
- Canny Edge Detection
- Probabilistic Hough Transform
- Geometric Line Fitting
- Temporal Smoothing

## Limitations

This implementation is designed as an interpretable classical computer vision baseline.

It works best when:

- Lane markings are clearly visible
- The road is approximately straight
- The camera perspective is relatively stable
- Lighting conditions are not extreme

Performance may decrease under conditions such as:

- Sharp road curves
- Nighttime driving
- Strong shadows
- Snow-covered roads
- Worn or damaged lane markings
- Severe vehicle occlusion
- Large changes in camera viewpoint
- Unusual lane colors or road environments

Several parameters are currently manually tuned, including:

- HSV thresholds
- Region-of-interest geometry
- Slope thresholds
- Hough Transform parameters
- Temporal smoothing factor

## Future Work

Possible extensions include:

- Curved-lane modeling using polynomial fitting
- Perspective transformation
- Camera calibration
- Adaptive HSV thresholds
- Dynamic region-of-interest estimation
- Confidence-based temporal tracking
- Missing-frame confidence decay
- More robust lane tracking under occlusion
- Integration with downstream vehicle perception systems
- Using road direction as an orientation prior for vehicle pose estimation

## Project Context

This project was developed as part of my research work at Tsinghua University, focusing on classical computer vision for road-scene perception.

The lane detection pipeline was designed as an interpretable baseline for extracting road geometry and estimating approximate lane direction from video.

The estimated road direction can also serve as an orientation prior for downstream vehicle perception and 3D orientation-estimation tasks.