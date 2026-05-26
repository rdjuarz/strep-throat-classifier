"""
Image preprocessing and anatomical feature extraction for throat images.

normalize_image() is the core preprocessing step applied to every image before
feature extraction. It uses CLAHE (Contrast Limited Adaptive Histogram
Equalization) on the L channel to correct for inconsistent lighting across
different phone cameras and flash conditions.

The anatomy functions (find_throat_opening, measure_redness, measure_whiteness)
were used during exploratory analysis to understand the dataset but are not
part of the main classification pipeline.
"""
import cv2
import numpy as np


def normalize_image(image_bgr):
    """Normalize brightness using CLAHE on the L channel in LAB color space.

    CLAHE equalizes local contrast without blowing out highlights. The 95th
    percentile clipping prevents overly bright spots (flash reflections,
    teeth) from dominating the normalization.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    threshold = np.percentile(l, 95)
    l = np.clip(l, 0, threshold)
    l = (l / threshold * 255).astype(np.uint8)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def find_throat_opening(image_bgr):
    """Detect the dark throat opening region using thresholding and contour fitting.

    Finds the largest dark region in the image and fits an ellipse to it.
    Returns geometric properties (center, size, aspect ratio, area ratio)
    or None if no suitable region is found.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    dark_thresh = np.percentile(blurred, 15)
    mask = (blurred < dark_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:
        return None
    ellipse = cv2.fitEllipse(largest)
    area = cv2.contourArea(largest)
    img_area = image_bgr.shape[0] * image_bgr.shape[1]
    center, (width, height), angle = ellipse
    if width == 0 or height == 0:
        return None
    aspect_ratio = min(width, height) / max(width, height)
    return {
        "center": center, "width": width, "height": height,
        "angle": angle, "aspect_ratio": aspect_ratio,
        "area_ratio": area / img_area, "contour": largest,
        "ellipse": ellipse, "mask": mask,
    }


def measure_redness(image_bgr, mask=None):
    """Measure redness intensity in the LAB a-channel (higher a = more red).

    Optionally restricts measurement to a masked region (e.g., throat opening).
    Returns mean, std, and 95th percentile of the a-channel values.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    a_channel = lab[:, :, 1]
    pixels = a_channel[mask > 0] if mask is not None else a_channel.flatten()
    if len(pixels) == 0:
        return None
    return {
        "mean_redness": float(np.mean(pixels)),
        "std_redness": float(np.std(pixels)),
        "max_redness": float(np.percentile(pixels, 95)),
    }


def measure_whiteness(image_bgr, roi_mask=None):
    """Detect white patches (possible exudate/pus) using HSV thresholds.

    White regions have high value (V > 180) and low saturation (S < 60).
    Returns the fraction of the ROI covered by white patches.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    white_mask = ((v > 180) & (s < 60)).astype(np.uint8)
    if roi_mask is not None:
        white_mask = white_mask & (roi_mask > 0).astype(np.uint8)
        total_pixels = np.sum(roi_mask > 0)
    else:
        total_pixels = white_mask.size
    if total_pixels == 0:
        return None
    return {"white_ratio": float(np.sum(white_mask)) / total_pixels, "white_mask": white_mask}
