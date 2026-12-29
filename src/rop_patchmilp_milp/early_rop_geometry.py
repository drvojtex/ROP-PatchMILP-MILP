"""Fixed staggered lattice of overlapping image patches; no segmentation input."""

from __future__ import annotations

import numpy as np

SIZE = 720
PATCH = 112
HORIZONTAL_STEP = 76
VERTICAL_STEP = 67
VERSION = "staggered_grid_112_h76_v67_foreground_v2"


def anchors() -> np.ndarray:
    """Return at most 85 candidate centers before RGB foreground filtering."""
    points = []
    for row in range(10):
        y = PATCH // 2 + VERTICAL_STEP * row
        x0 = PATCH // 2 if row % 2 == 0 else PATCH // 2 + HORIZONTAL_STEP // 2
        for x in range(x0, SIZE - PATCH // 2 + 1, HORIZONTAL_STEP):
            points.append((x, y))
    result = np.asarray(points, dtype=np.int16)
    if result.shape != (85, 2):
        raise AssertionError(f"Unexpected lattice: {result.shape}")
    return result


def crop_patches(image: np.ndarray, positions: np.ndarray | None = None) -> np.ndarray:
    """Crop RGB+wavelet together, padding the black image background with zero."""
    if image.shape != (SIZE, SIZE, 4):
        raise ValueError("Expected aligned 720x720 RGB+wavelet input")
    if positions is None:
        positions = anchors()
    half = PATCH // 2
    padded = np.pad(image, ((half, half), (half, half), (0, 0)), mode="constant")
    patches = np.stack(
        [padded[int(y) : int(y) + PATCH, int(x) : int(x) + PATCH] for x, y in positions]
    )
    if patches.shape[1:] != (PATCH, PATCH, 4):
        raise AssertionError(f"Bad crops: {patches.shape}")
    return patches
