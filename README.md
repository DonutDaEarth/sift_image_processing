# SIFT Feature Detection and Matching

A complete implementation of **Scale-Invariant Feature Transform (SIFT)** for detecting, describing, and matching features between images using OpenCV and Python.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Results](#results)
- [Applications](#applications)
- [Troubleshooting](#troubleshooting)
- [References](#references)

## 🔍 Overview

This project demonstrates the SIFT algorithm for computer vision tasks. SIFT is a powerful feature detection method that identifies distinctive keypoints in images and creates descriptors that are invariant to scale, rotation, and illumination changes.

**Key Capabilities:**

- Detect keypoints in images at multiple scales
- Generate 128-dimensional descriptors for each keypoint
- Match features between different images
- Visualize detected features and matches

## ✨ Features

- **Robust Feature Detection**: Finds distinctive points invariant to transformations
- **SIFT/ORB Fallback**: Automatically uses SIFT if available, falls back to ORB
- **Comprehensive Visualization**: Display keypoints with scale and orientation
- **Feature Matching**: Match corresponding features between image pairs
- **Educational Notebook**: Step-by-step explanation with markdown documentation

## 📦 Requirements

- Python 3.7+
- OpenCV (with SIFT support)
- NumPy
- Matplotlib

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd "path/to/sift/folder"
```

### 2. Install Dependencies

```bash
pip install opencv-contrib-python numpy matplotlib
```

**Note**: Use `opencv-contrib-python` to get SIFT support. The standard `opencv-python` package may not include patented algorithms.

### 3. Verify Installation

```python
import cv2
print(cv2.__version__)  # Should print 4.x.x or higher
```

## 💻 Usage

### Running the Jupyter Notebook

1. **Open the notebook:**

   ```bash
   jupyter notebook sift.ipynb
   ```

2. **Execute cells in order:**
   - Cell 1: Import libraries and initialize SIFT detector
   - Cell 2: Load two images for comparison
   - Cell 3: Extract SIFT features from both images
   - Cell 4-5: Visualize keypoints on each image
   - Cell 6: Match features between images
   - Cell 7: Visualize the top 50 matches

### Using the Sift_Operations Module

```python
from Sift_Operations import *

# Load and convert images to grayscale
import cv2
img1 = cv2.imread('image1.jpg')
img2 = cv2.imread('image2.jpg')
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Extract features
kp1, des1 = extract_sift_features(gray1)
kp2, des2 = extract_sift_features(gray2)

# Match features
matches = match_features(des1, des2)

# Visualize
showing_sift_features(gray1, img1, kp1)
img_matches = draw_matches(img1, kp1, img2, kp2, matches)
```

## 📁 Project Structure

```
sift/
├── sift.ipynb              # Main Jupyter notebook with full implementation
├── Sift_Operations.py      # SIFT utility module
├── README.md               # This file
├── turtlerock.jpg          # Sample image 1
├── turtlerock1.webp        # Sample image 1 (alternative)
├── turtlerock2.jpg         # Sample image 2
└── twinlake.jpg            # Sample image 2 (alternative)
```

## 🔧 How It Works

### 1. **Feature Detection**

SIFT detects keypoints at different scales using a Difference-of-Gaussians (DoG) approach:

- Build a scale-space pyramid
- Find local extrema in DoG images
- Refine keypoint locations for sub-pixel accuracy

### 2. **Descriptor Computation**

For each keypoint, SIFT creates a 128-dimensional descriptor:

- Compute gradient magnitudes and orientations in a region around the keypoint
- Create histograms of gradient orientations in 4×4 sub-regions
- Concatenate into a 128-element feature vector (16 regions × 8 bins)

### 3. **Feature Matching**

Match descriptors between images:

- **Brute Force Matcher**: Compare every descriptor from image 1 with every descriptor from image 2
- **Distance Metric**: Use L2 (Euclidean) distance for SIFT descriptors
- **Cross-check**: Ensure bidirectional consistency
- **Sorting**: Rank matches by distance (lower = better)

### 4. **Visualization**

Display results:

- **Keypoints**: Circles showing scale and orientation
- **Matches**: Colored lines connecting corresponding features

## 📊 Results

### Example Output

**Image 1 (turtlerock.jpg):**

- Detected: 1,703 keypoints
- Descriptor shape: (1703, 128)

**Image 2 (twinlake.jpg):**

- Detected: 344 keypoints
- Descriptor shape: (344, 128)

**Matching:**

- Total matches: 124
- Best match distance: 104.29
- Worst match distance: 390.95

### Interpretation

- **High keypoint count**: Images have rich texture and detail
- **Good match count**: ~124 matches indicate significant overlap or similar features
- **Low match distances**: Values around 100-200 suggest reliable correspondences

## 🎯 Applications

SIFT is widely used in computer vision for:

1. **Panorama Stitching**

   - Align and merge multiple overlapping photos
   - Create wide-angle or 360° panoramas

2. **Object Recognition**

   - Identify objects regardless of scale, rotation, or viewpoint
   - Build visual search engines

3. **3D Reconstruction**

   - Match features across multiple views
   - Triangulate 3D points from 2D correspondences

4. **Image Registration**

   - Align medical images (MRI, CT scans)
   - Register satellite or aerial imagery

5. **Augmented Reality**

   - Track planar surfaces for AR overlay
   - Recognize markers or objects in real-time

6. **Visual SLAM (Simultaneous Localization and Mapping)**

   - Robot navigation and mapping
   - Self-driving car perception

7. **Image Retrieval**
   - Search similar images in large databases
   - Content-based image search

## 🐛 Troubleshooting

### ModuleNotFoundError: No module named 'Sift_Operations'

**Solution**: Ensure `Sift_Operations.py` is in the same folder as your notebook or Python script.

### AttributeError: module 'cv2' has no attribute 'SIFT_create'

**Solution**: Install OpenCV with contrib modules:

```bash
pip uninstall opencv-python
pip install opencv-contrib-python
```

### AttributeError: module 'cv2' has no attribute 'xfeatures2d'

**Solution**: Use the updated `Sift_Operations.py` that tries `cv2.SIFT_create()` first. The module automatically falls back to ORB if SIFT is unavailable.

### Images not loading

**Solution**: Verify image files are in the same directory as the notebook:

```python
import os
print(os.listdir('.'))  # List files in current directory
```

### Kernel restart required after editing Sift_Operations.py

**Solution**: The notebook includes auto-reload code. Just rerun Cell 1:

```python
import importlib
import Sift_Operations
importlib.reload(Sift_Operations)
```

## 📚 References

### Papers

- **Original SIFT Paper**: Lowe, D. G. (2004). "Distinctive Image Features from Scale-Invariant Keypoints". _International Journal of Computer Vision_, 60(2), 91-110.
- **SIFT Introduction**: Lowe, D. G. (1999). "Object Recognition from Local Scale-Invariant Features". _ICCV_.

### Documentation

- [OpenCV SIFT Tutorial](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html)
- [OpenCV Feature Matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)
- [SIFT on Wikipedia](https://en.wikipedia.org/wiki/Scale-invariant_feature_transform)

### Tools & Libraries

- [OpenCV](https://opencv.org/) - Open Source Computer Vision Library
- [NumPy](https://numpy.org/) - Numerical computing in Python
- [Matplotlib](https://matplotlib.org/) - Visualization library

## 👨‍💻 Implementation Details

### Module Functions

**`Sift_Operations.py`** provides:

```python
# Core Functions
extract_sift_features(gray_image)
    # Returns: (keypoints, descriptors)

match_features(des1, des2)
    # Returns: sorted list of cv2.DMatch objects

# Visualization Functions
showing_sift_features(gray_image, color_image, keypoints, figsize=(10,8))
    # Displays keypoints with matplotlib

draw_matches(img1, kp1, img2, kp2, matches, max_matches=50)
    # Returns: image with drawn matches

# Utility Functions
get_detector_name()
    # Returns: 'sift' or 'orb'
```

### Algorithm Parameters

**SIFT Detection:**

- Uses default OpenCV parameters
- No manual threshold tuning required

**ORB Fallback (if SIFT unavailable):**

- `nfeatures=2000`: Detect up to 2000 keypoints
- Binary descriptors (faster but less distinctive than SIFT)

**Matching:**

- `crossCheck=True`: Bidirectional consistency check
- Distance threshold: None (uses all matches, sorted by quality)

## 🎓 Educational Use

This project is designed for educational purposes in:

- Computer Vision courses
- Pattern Recognition classes
- Image Processing labs
- Machine Learning projects

**Learning Outcomes:**

1. Understand feature detection and description
2. Learn scale-space theory
3. Practice descriptor matching techniques
4. Visualize computer vision algorithms
5. Apply SIFT to real-world image pairs

## 📝 License

This project is provided for educational purposes. SIFT patent expired in 2020 and is now free to use.

## 🤝 Contributing

Feel free to:

- Add more example images
- Improve visualization styles
- Implement additional matching algorithms (FLANN, etc.)
- Add performance benchmarks
- Create comparison with other feature detectors (ORB, AKAZE, etc.)

---

**Created for**: Pattern Recognition & Image Processing
**Last Updated**: October 2025  
**OpenCV Version**: 4.12.0+
