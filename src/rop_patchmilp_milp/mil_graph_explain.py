"""Patch footprints and wavelet continuity on overlapping regions."""

import cv2
import numpy as np

from .early_rop_geometry import PATCH, SIZE

EDGE_COST = 0.30


def rectangle(center):
    x, y = map(int, center)
    half = PATCH // 2
    return x - half, y - half, x + half, y + half


def graph_edges(boxes, wave, field):
    """Link overlapping boxes using the strength and direction of a shared ridge."""
    gx = cv2.Sobel(wave, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(wave, cv2.CV_32F, 0, 1)
    depth = cv2.distanceTransform(field.astype(np.uint8), cv2.DIST_L2, 5)
    nx = cv2.Sobel(depth, cv2.CV_32F, 1, 0)
    ny = cv2.Sobel(depth, cv2.CV_32F, 0, 1)
    strength_scale = max(float(np.quantile(wave[field], 0.90)), 1e-6)
    edges = [{} for _ in boxes]
    for i, a in enumerate(boxes):
        for j in range(i):
            b = boxes[j]
            x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            overlap = np.s_[y0:y1, x0:x1]
            cue, inside = wave[overlap], field[overlap]
            weights = cue * inside
            # Ridge direction is perpendicular to the gradient. Compare it
            # with the direction between the two crop centers.
            dx, dy = a[0] - b[0], a[1] - b[1]
            gxx, gyy = gx[overlap], gy[overlap]
            energy = float((weights * (gxx**2 + gyy**2)).sum())
            alignment = float((weights * (dy * gxx - dx * gyy) ** 2).sum()) / max(
                (dx * dx + dy * dy) * energy, 1e-9
            )
            strength = (
                min(float(np.quantile(cue[inside], 0.90)) / strength_scale, 1)
                if inside.any()
                else 0
            )
            border = float(weights[depth[overlap] <= 16].sum()) / max(float(weights.sum()), 1e-6)
            continuity = strength * max(0.0, 2 * alignment - 1)
            nnx, nny = nx[overlap], ny[overlap]
            normal_sq = nnx**2 + nny**2
            follows_border = (nnx * gxx + nny * gyy) ** 2 / np.maximum(
                normal_sq * (gxx**2 + gyy**2), 1e-9
            )
            border_alignment = float(
                (weights * follows_border * (depth[overlap] <= 16)).sum()
            ) / max(float(weights.sum()), 1e-6)
            cost = EDGE_COST * (1 - continuity + border_alignment)
            edge = dict(
                cost=cost,
                alignment=alignment,
                strength=strength,
                border_fraction=border,
                border_alignment=border_alignment,
            )
            edges[i][j] = edges[j][i] = edge
    return edges


def region_mask(positions, nodes):
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    for i in nodes:
        x0, y0, x1, y1 = rectangle(positions[i])
        mask[y0:y1, x0:x1] = True
    return mask
