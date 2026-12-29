"""Localise lesions from MIL scores using a patch graph and wavelet tracing."""

import cv2
import numpy as np
import torch
from skimage.graph import MCP_Geometric
from torch.nn import functional as F

from ..early_rop_data import MEAN, STD
from ..early_rop_geometry import PATCH, anchors, crop_patches
from ..mil_graph_explain import graph_edges, rectangle, region_mask
from ..mil_path_ilp import solve_path
from .pixel_trace import joint_trace

GRAPH_THRESHOLD = 96

ROUTE_SIGMA = 7.0


@torch.inference_mode()
def mil_outputs(model, rgb, wave, field):
    positions = anchors()
    positions = positions[field[positions[:, 1], positions[:, 0]]]
    image = np.dstack((rgb.astype(np.float32) / 255, wave))
    patches = crop_patches(image, positions)
    tensor = torch.from_numpy(np.ascontiguousarray(((patches - MEAN) / STD).transpose(0, 3, 1, 2)))
    f = model.features(tensor)
    emb = torch.cat((F.adaptive_avg_pool2d(f, 1), F.adaptive_max_pool2d(f, 1)), 1).flatten(1)
    scores = model.patch_head(emb).flatten()
    k = min(model.topk, len(scores))
    logit = model.image_bias + model.temperature * (
        torch.logsumexp(scores.topk(k).values / model.temperature, dim=0) - np.log(k)
    )
    return positions, scores.numpy(), float(logit.sigmoid())


def trace_single_box(wave, roi, center):
    """Trace a local line when one crop contains an elongated wavelet component."""
    step = 2
    smooth = cv2.GaussianBlur(wave, (0, 0), 1.5)[::step, ::step]
    valid = roi[::step, ::step]
    seeds = smooth[valid]
    if not len(seeds) or seeds.max() < 0.18:
        return None
    cutoff = max(0.15, float(np.quantile(seeds, 0.85)), 0.43 * float(seeds.max()))
    selected = ((smooth >= cutoff) & valid).astype(np.uint8)
    selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(selected * valid.astype(np.uint8))
    cy, cx = np.array(center[::-1]) / step
    best = None
    for label in np.unique(labels):
        if label == 0:
            continue
        coords = np.argwhere(labels == label)
        if len(coords) < 10:
            continue
        centered = coords - coords.mean(0)
        values, vectors = np.linalg.eigh(centered.T @ centered / len(coords))
        if values[-1] < 2.5 * max(values[0], 1.0):
            continue
        proj = centered @ vectors[:, -1]
        ends = np.quantile(proj, [0.08, 0.92])
        span = float(ends[1] - ends[0])
        if span * step < 16:
            continue
        a, b = (tuple(coords[np.argmin(abs(proj - t))]) for t in ends)
        strength = float(smooth[tuple(coords.T)].mean())
        offset = np.linalg.norm(coords.mean(0) - [cy, cx]) * step
        merit = span * strength / (1 + offset / 56)
        if best is None or merit > best[0]:
            best = merit, a, b
    if best is None:
        return None
    _, a, b = best
    solver = MCP_Geometric(
        np.where(valid, 0.6 + 4 * (1 - smooth) ** 2, np.inf), fully_connected=True
    )
    distance, _ = solver.find_costs([a], [b])
    if not np.isfinite(distance[b]):
        return None
    route = solver.traceback(b)
    line = np.zeros_like(roi, np.uint8)
    for (y, x), (yy, xx) in zip(route[:-1], route[1:], strict=True):
        cv2.line(line, (x * step, y * step), (xx * step, yy * step), 1, 1)
    return line if line.any() else None


def path_pixel_scores(wave, field, centers, *, singleton_trace=False):
    roi = region_mask(centers, range(len(centers))) & field
    if len(centers) == 1 and singleton_trace:
        line = trace_single_box(wave, roi, list(centers[0]))
    else:
        line = joint_trace(cv2.GaussianBlur(wave, (0, 0), 2), roi, centers)
    score = wave
    if line is not None:
        distance = cv2.distanceTransform(1 - line, cv2.DIST_L2, 5)
        score = 0.65 * np.exp(-0.5 * (distance / ROUTE_SIGMA) ** 2) + 0.35 * wave
    return score, roi, line is not None


def path_to_mask(wave, field, centers, *, singleton_trace=False):
    score, roi, traced = path_pixel_scores(wave, field, centers, singleton_trace=singleton_trace)
    return roi & (np.rint(score * 255) >= GRAPH_THRESHOLD), traced


def graph_mask_from_boxes(
    positions, logits, wave, field, *, singleton_trace=False, node_bonus=None, max_boxes=None
):
    """Select a box path with MILP, then render it on the wavelet map."""
    edge_data = graph_edges([rectangle(p) for p in positions], wave, field)
    support = np.zeros((len(positions), len(positions)))
    for i, neighbors in enumerate(edge_data):
        for j, edge in neighbors.items():
            continuity = edge["strength"] * max(0.0, 2 * edge["alignment"] - 1)
            support[i, j] = max(0.0, continuity - edge["border_alignment"])
    path, diagnostics = solve_path(
        positions,
        logits,
        field,
        PATCH,
        time_limit=2.0,
        line_support=support,
        node_bonus=node_bonus,
        max_boxes=max_boxes,
    )
    centers = positions[path]
    mask, traced = path_to_mask(wave, field, centers, singleton_trace=singleton_trace)
    diagnostics["traced_pixels"] = traced
    return mask, centers.tolist(), diagnostics


BONUS = 0.35


def extend_trace(core, roi, wave):
    """Bounded geodesic hysteresis seeded by strong pixels on the MILP trace mask."""
    strong = np.rint(wave * 255) >= GRAPH_THRESHOLD
    seeds = core & strong
    if not seeds.any():
        return core.copy()
    threshold = GRAPH_THRESHOLD / 255
    # A step at the high threshold costs two pixels; weak corridors cost more.
    cost = 1 + (threshold / np.maximum(wave, threshold / 2)) ** 2
    cost = np.where(roi & (wave >= threshold / 2), cost, np.inf)
    # Crop the pixel graph to the envelope of the allowable boxes.
    y, x = np.where(roi)
    area = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    graph = MCP_Geometric(cost[area], fully_connected=True)
    distances, _ = graph.find_costs(np.argwhere(seeds[area]))
    extended = core.copy()
    extended[area] |= (distances <= PATCH / 2) & strong[area]
    return extended


def secondary_trace(positions, ranked, core_roi, wave, field):
    """One corroborated ridge outside a singleton, selected without a lesion mask.

    Require a wavelet component spanning the exclusive parts of two overlapping
    crops. Score elongated components by strength, span and the two MIL ranks.
    """
    strong = np.rint(wave * 255) >= GRAPH_THRESHOLD
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    best_score = 0.0
    selected = np.zeros_like(field)
    pair = []
    for a, i in enumerate(ranked):
        for b in range(a + 1, len(ranked)):
            j = ranked[b]
            centers = positions[[i, j]]
            if np.linalg.norm(centers[0] - centers[1]) > 80:
                continue
            rects = np.array([rectangle(p) for p in centers])
            x0, y0 = rects[:, :2].min(axis=0)
            x1, y1 = rects[:, 2:].max(axis=0)
            area = np.s_[y0:y1, x0:x1]
            box_masks = np.zeros((2, y1 - y0, x1 - x0), bool)
            for box, (left, top, right, bottom) in zip(box_masks, rects, strict=True):
                box[top - y0 : bottom - y0, left - x0 : right - x0] = True
            first, second = box_masks
            allowed = (first | second) & field[area] & ~core_roi[area]
            seeds = strong[area] & allowed
            closed = cv2.morphologyEx(seeds.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            n, labels = cv2.connectedComponents((closed & allowed).astype(np.uint8))
            for label in range(1, n):
                member = (labels == label) & seeds
                if not (member & first & ~second).any() or not (member & second & ~first).any():
                    continue
                xy = np.argwhere(member)
                if len(xy) < 3:
                    continue
                eigen = np.maximum(np.linalg.eigvalsh(np.cov(xy.T)), 0.0)
                if eigen[1] < 2.5 * max(eigen[0], 1.0):
                    continue
                strength = wave[area][member].mean()
                score = strength * np.sqrt(eigen[1]) / np.sqrt((1 + a) * (1 + b))
                if score > best_score:
                    best_score = score
                    selected.fill(False)
                    selected[area] = (labels == label) & allowed
                    pair = centers.tolist()
    return selected, pair


def soft_top8_mask(
    positions,
    scores,
    wave,
    field,
    k,
    temperature,
):
    best, indices = torch.as_tensor(scores).topk(min(k, len(scores)))
    weights = np.zeros_like(scores)
    weights[indices.numpy()] = torch.softmax(best / temperature, dim=0).numpy()
    core, path, solver = graph_mask_from_boxes(
        positions, scores, wave, field, singleton_trace=True, node_bonus=BONUS * weights
    )
    core_roi = region_mask(path, range(len(path)))
    roi = (core_roi | region_mask(positions, indices.tolist())) & field
    extension = extend_trace(core, roi, wave)
    corroboration = np.zeros_like(field)
    pair = []
    if len(path) == 1:
        corroboration, pair = secondary_trace(positions, indices.tolist(), core_roi, wave, field)
    return extension | corroboration, extension, core, core_roi & field, path, solver, pair
