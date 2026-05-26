import cv2
import numpy as np


def normalize_image(image_bgr):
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
