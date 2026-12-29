"""Per-image overlap and specificity in the visible retinal field."""

import numpy as np
from scipy.ndimage import label


def measurements(mask, lesion):
    hit = mask & lesion
    intersection = int(hit.sum())
    fp = int(mask.sum()) - intersection
    size = int(lesion.sum())
    tn = lesion.size - size - fp
    components, n = label(hit, structure=np.ones((3, 3), np.uint8))
    largest = int(np.bincount(components[hit]).max()) if n else 0
    return dict(
        iou=intersection / (size + fp),
        f1=2 * intersection / (size + int(mask.sum())),
        sensitivity=intersection / size,
        specificity=tn / (tn + fp),
        largest_connected_overlap=largest / size,
        pixels=int(mask.sum()),
    )


def evaluate_mask(mask, lesion, field):
    result = measurements(mask, lesion)
    negatives = field & ~lesion
    result["field_specificity"] = float((negatives & ~mask).sum() / negatives.sum())
    return result
