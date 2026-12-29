"""Visible retinal field used only to suppress wavelet border artifacts."""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 720


def visible_field(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape != (SIZE, SIZE, 3):
        raise ValueError("Expected 720x720 RGB image")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    if mask.sum() < SIZE * SIZE * 0.15:
        yy, xx = np.ogrid[:SIZE, :SIZE]
        mask = (
            ((xx - (SIZE - 1) / 2) ** 2 + (yy - (SIZE - 1) / 2) ** 2) < (SIZE * 0.43) ** 2
        ).astype(np.uint8)
    return mask.astype(bool)
