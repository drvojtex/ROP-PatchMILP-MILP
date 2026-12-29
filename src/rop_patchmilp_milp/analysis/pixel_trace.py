"""Trace a pixel path through adjacent patch regions on a wavelet map."""

import cv2
import numpy as np
from skimage.graph import MCP_Geometric

from ..early_rop_geometry import SIZE
from ..mil_graph_explain import region_mask

STEP = 4


def anchor_candidates(cue, allowed, center):
    x, y = np.array(center) / STEP
    yy, xx = np.indices(cue.shape)
    radial = (xx - x) ** 2 + (yy - y) ** 2
    radius = 40 / STEP
    merit = np.where(allowed & (radial <= radius**2), cue - 0.18 * radial / radius**2, -np.inf)
    candidates = []
    for _ in range(4):
        p = np.unravel_index(np.argmax(merit), merit.shape)
        if not np.isfinite(merit[p]):
            break
        candidates.append(p)
        merit[(yy - p[0]) ** 2 + (xx - p[1]) ** 2 <= (12 / STEP) ** 2] = -np.inf
    return candidates


def joint_trace(cue, roi, centers):
    """Jointly select one anchor per box and its connecting paths on the pixel graph."""
    small = cue[STEP // 2 :: STEP, STEP // 2 :: STEP]
    allowed = roi[STEP // 2 :: STEP, STEP // 2 :: STEP]
    options = [anchor_candidates(small, allowed, np.asarray(c) - STEP // 2) for c in centers]
    if not all(options) or len(options) < 2:
        return None
    costs = np.where(allowed, 0.6 + 3 * (1 - small) ** 2, np.inf)
    state = np.array([-1.5 * small[p] for p in options[0]])
    transitions = []
    for i, (source, dest) in enumerate(zip(options[:-1], options[1:], strict=True)):
        # Consecutive ILP boxes overlap. Keep each connection near its pair
        # so a strong line elsewhere cannot pull the trace across the retina.
        pair_roi = region_mask(centers[i : i + 2], range(2))[STEP // 2 :: STEP, STEP // 2 :: STEP]
        pair_cost = np.where(pair_roi, costs, np.inf)
        weights = np.full((len(source), len(dest)), np.inf)
        routes = {}
        for j, p in enumerate(source):
            solver = MCP_Geometric(pair_cost, fully_connected=True)
            dist, _ = solver.find_costs([p], dest)
            for k, q in enumerate(dest):
                if np.isfinite(dist[q]):
                    routes[j, k] = solver.traceback(q)
                    weights[j, k] = state[j] + dist[q] - 1.5 * small[q]
        previous = weights.argmin(axis=0)
        state = weights[previous, np.arange(len(dest))]
        if not np.isfinite(state).any():
            return None
        transitions.append((previous, routes))
    j = int(state.argmin())
    line = np.zeros((SIZE, SIZE), np.uint8)
    for previous, routes in reversed(transitions):
        i = previous[j]
        path = routes[i, j]
        for a, b in zip(path[:-1], path[1:], strict=True):
            cv2.line(
                line,
                (a[1] * STEP + STEP // 2, a[0] * STEP + STEP // 2),
                (b[1] * STEP + STEP // 2, b[0] * STEP + STEP // 2),
                1,
                1,
            )
        j = i
    return line if line.any() else None
