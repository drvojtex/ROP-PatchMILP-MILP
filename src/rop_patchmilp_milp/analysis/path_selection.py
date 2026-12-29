"""Matched path-length and pixel-budget controls for graph optimisation."""

from collections import deque
from statistics import mean

import numpy as np

from ..mil_path_ilp import MAX_EDGE_DISTANCE
from .graph_localisation import GRAPH_THRESHOLD, path_pixel_scores

BUDGETS = (0.015, 0.025, 0.04)

FIXED_BOX_LIMIT = 8

METRICS = ("iou", "f1", "sensitivity", "field_specificity", "pixels")


def greedy_path(positions, scores, limit):
    """Start at the highest logit and append the highest available endpoint neighbor."""
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    neighbors = (distances <= MAX_EDGE_DISTANCE) & (distances > 0)
    remaining = np.ones(len(scores), dtype=bool)
    first = int(np.argmax(scores))
    remaining[first] = False
    path = deque([first])
    while len(path) < limit:
        left, right = path[0], path[-1]
        candidates = np.flatnonzero(remaining & (neighbors[left] | neighbors[right]))
        if not len(candidates):
            break
        chosen = int(candidates[np.argmax(scores[candidates])])
        if neighbors[right, chosen]:
            path.append(chosen)
        else:
            path.appendleft(chosen)
        remaining[chosen] = False
    return positions[list(path)].tolist()


def ranked_pixels(wavelet, field, path):
    """Rank pixels from the shared, thresholded renderer for all area budgets."""
    score, roi, _ = path_pixel_scores(wavelet, field, path, singleton_trace=True)
    eligible = np.flatnonzero(roi & (np.rint(score * 255) >= GRAPH_THRESHOLD))
    return eligible[np.argsort(-score.ravel()[eligible], kind="stable")]


def mask_for_budget(ranked, shape, budget):
    mask = np.zeros(shape, dtype=bool)
    mask.flat[ranked[:budget]] = True
    return mask


def summarize_pair(items, key, mask_budget):
    scores = {
        method: [row[key]["metrics"][mask_budget][method] for row in items]
        for method in ("milp", "greedy")
    }
    summary = {
        method: {m: mean(r[m] for r in values) for m in METRICS}
        for method, values in scores.items()
    }
    for method, values in scores.items():
        summary[method].update(
            misses=sum(r["sensitivity"] == 0 for r in values),
            under_budget=sum(
                r["pixels"] < row["budgets"][mask_budget]
                for row, r in zip(items, values, strict=True)
            ),
            boxes=mean(len(row[key]["paths"][method]) for row in items),
        )
    diff = np.array(
        [a["iou"] - b["iou"] for a, b in zip(scores["milp"], scores["greedy"], strict=True)]
    )
    mean_delta = float(diff.mean())
    rng = np.random.default_rng(20261126)
    bootstrap = np.concatenate(
        [diff[rng.integers(len(diff), size=(1_000, len(diff)))].mean(axis=1) for _ in range(30)]
    )
    exceedances = 0
    for _ in range(100):
        signs = rng.choice([-1, 1], size=(1_000, len(diff)))
        permuted = (diff * signs).mean(axis=1)
        exceedances += int((np.abs(permuted) >= max(0.0, abs(mean_delta) - 1e-12)).sum())
    p_value = (1 + exceedances) / (1 + 100_000)
    summary["paired"] = dict(
        mean_delta=mean_delta,
        percentile_bootstrap_ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        sign_flip_p=p_value,
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        ties=int((diff == 0).sum()),
        different_box_counts=sum(
            len(row[key]["paths"]["milp"]) != len(row[key]["paths"]["greedy"]) for row in items
        ),
    )
    return summary
