"""Full-image undecimated B3-spline wavelet cue for RGB classifiers."""

import cv2
import numpy as np

from .support import SIZE, visible_field

LEVELS = (2, 3, 4)
_B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16
# The cumulative radius of four undecimated B3 filters is 2*(1+2+4+8).
_BORDER_GUARD = 30
MODEL_WAVELET_VERSION = "dark_coarse_equal_v1"


def _kernel(level: int) -> np.ndarray:
    step = 2 ** (level - 1)
    kernel = np.zeros(4 * step + 1, np.float32)
    kernel[::step] = _B3
    return kernel


def _normalize_peak(array: np.ndarray, field: np.ndarray) -> np.ndarray:
    peak = float(np.quantile(array[field], 0.99))
    return array / max(peak, 1e-6)


def model_heatmap_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Combine dark and unsigned coarse responses normalised on the full field."""
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image of shape 720x720x3")
    field = visible_field(rgb) & (rgb.max(axis=2) > 5)
    if not field.any():
        raise ValueError("No visible retinal field")
    distance_to_background = cv2.distanceTransform(field.astype(np.uint8), cv2.DIST_L2, 5)
    analysis_field = field & (distance_to_background >= _BORDER_GUARD)
    if not analysis_field.any():
        raise ValueError("No retinal field beyond wavelet border support")
    smooth = rgb[:, :, 1].astype(np.float32) / 255
    response = np.zeros((SIZE, SIZE), np.float32)
    # A separate, coarse signed-contrast cue preserves possible boundary
    # structures. It is not a demarcation-line segmentation.
    coarse_response = np.zeros_like(response)
    for level in range(1, max(LEVELS) + 1):
        kernel = _kernel(level)
        next_smooth = cv2.sepFilter2D(
            smooth, cv2.CV_32F, kernel, kernel, borderType=cv2.BORDER_REFLECT_101
        )
        detail = smooth - next_smooth
        if level in LEVELS:
            # Dark vessel centres have negative coefficients on a light fundus.
            ridge = np.maximum(-detail, 0)
            response = np.maximum(response, _normalize_peak(ridge, analysis_field))
            if level >= 3:
                coarse_response = np.maximum(
                    coarse_response, _normalize_peak(np.abs(detail), analysis_field)
                )
        smooth = next_smooth
    response[~analysis_field] = 0
    coarse_response[~analysis_field] = 0
    return (0.5 * np.clip(response, 0, 1) + 0.5 * np.clip(coarse_response, 0, 1)).astype(np.float32)
