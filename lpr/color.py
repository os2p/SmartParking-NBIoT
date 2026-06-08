from __future__ import annotations

import cv2
import numpy as np


def estimate_plate_color(crop: np.ndarray) -> str:
    if crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (90, 50, 40), (130, 255, 255))
    green_mask = cv2.inRange(hsv, (35, 35, 40), (90, 255, 255))
    total = crop.shape[0] * crop.shape[1]
    blue_score = float(np.count_nonzero(blue_mask)) / total
    green_score = float(np.count_nonzero(green_mask)) / total
    if green_score > blue_score and green_score > 0.08:
        return "green"
    if blue_score > 0.08:
        return "blue"
    return "unknown"

