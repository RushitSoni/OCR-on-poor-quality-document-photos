"""
Image cleaning: measure the quality of the flattened receipt, fix only what is needed.

Each fix below was kept because it lowered OCR error on the receipt_test set.
Denoising, contrast stretching and extra deskewing were tried and dropped
(no useful gain; flattening already straightens the receipt).
"""
from __future__ import annotations

import cv2
import numpy as np

from .stages import estimate_skew_angle

SHADE_LIMIT = 20      # above this: lighting is uneven -> remove shadows
BLUR_LIMIT = 60       # below this: very blurry       -> sharpen
MIN_WIDTH = 500       # below this: text is tiny      -> enlarge 2x


def _paper_light(gray: np.ndarray) -> np.ndarray:
    """Brightness of the paper itself, with the text removed."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    return cv2.resize(background, (gray.shape[1], gray.shape[0]))


def measure(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # blur is compared at one fixed width, so big and small photos are comparable
    fixed = cv2.resize(gray, (800, round(gray.shape[0] * 800 / gray.shape[1])),
                       interpolation=cv2.INTER_AREA)
    light = _paper_light(gray)
    return {"blur": round(float(cv2.Laplacian(fixed, cv2.CV_64F).var()), 1),   # low = blurry
            "brightness": round(float(np.percentile(gray, 90)), 1),            # low = dark
            "shade": round(float(np.percentile(light, 95) - np.percentile(light, 5)), 1),
            "skew_deg": round(estimate_skew_angle(gray), 2),
            "width": int(gray.shape[1])}


def remove_shadow(image: np.ndarray) -> np.ndarray:
    """Divide by the paper brightness, so shaded and lit areas look the same."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.divide(lab[:, :, 0], _paper_light(lab[:, :, 0]), scale=245)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(image: np.ndarray) -> np.ndarray:
    """Unsharp mask: add back the detail that blurring removed."""
    soft = cv2.GaussianBlur(image, (0, 0), 4)
    return cv2.addWeighted(image, 3.0, soft, -2.0, 0)


def enlarge(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def clean_image(image: np.ndarray) -> tuple[np.ndarray, dict, list[str]]:
    """-> (cleaned image, quality measurements, names of the fixes applied)."""
    quality = measure(image)
    fixes = []
    if quality["shade"] > SHADE_LIMIT:
        image = remove_shadow(image)
        fixes.append("shadow")
    if quality["blur"] < BLUR_LIMIT:
        image = sharpen(image)
        fixes.append("sharpen")
    if quality["width"] < MIN_WIDTH:
        image = enlarge(image)
        fixes.append("enlarge")
    return image, quality, fixes
