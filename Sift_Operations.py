import cv2
import numpy as np
import matplotlib.pyplot as plt


def _create_detector():
    """Create a SIFT detector if available, otherwise fall back to ORB."""
    # Try SIFT (available in newer OpenCV versions)
    try:
        sift = cv2.SIFT_create()
        return sift, 'sift'
    except Exception:
        pass

    # Try older xfeatures2d SIFT (contrib builds)
    try:
        sift = cv2.xfeatures2d.SIFT_create()
        return sift, 'sift'
    except Exception:
        pass

    # Fallback to ORB
    orb = cv2.ORB_create(nfeatures=2000)
    return orb, 'orb'


_detector, _detector_name = _create_detector()


def extract_sift_features(img):
    """Extract keypoints and descriptors from a grayscale image."""
    if len(img.shape) != 2:
        raise ValueError('extract_sift_features expects a grayscale image (2D array)')
    
    keypoints, descriptors = _detector.detectAndCompute(img, None)
    return keypoints, descriptors


def showing_sift_features(gray_image, color_image, key_points, figsize=(10, 8)):
    """Draw and display SIFT/ORB keypoints using matplotlib."""
    if color_image is None:
        if gray_image is None:
            raise ValueError('Either gray_image or color_image must be provided')
        color_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

    img_kp = cv2.drawKeypoints(color_image, key_points, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # Display inline using matplotlib
    plt.figure(figsize=figsize)
    plt.axis('off')
    plt.imshow(cv2.cvtColor(img_kp, cv2.COLOR_BGR2RGB))
    plt.show()

    return img_kp


def get_detector_name():
    """Return the name of the detector being used ('sift' or 'orb')."""
    return _detector_name


def match_features(des1, des2):
    """Match descriptors between two images."""
    if des1 is None or des2 is None:
        return []

    if _detector_name == 'sift':
        # SIFT descriptors are floats
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    else:
        # ORB descriptors are uint8 (binary)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    return matches


def draw_matches(img1, kp1, img2, kp2, matches, max_matches=50):
    """Draw top matches between two images and return the visualization image."""
    drawn = cv2.drawMatches(img1, kp1, img2, kp2, matches[:max_matches], None, flags=2)
    return drawn
