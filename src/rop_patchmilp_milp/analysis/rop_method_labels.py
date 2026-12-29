"""Display names for the ROP study. Keys identify the evaluated masks.

Percentages in localisation method names refer to a cap on the mask area
relative to the retinal field. The 96/255 variant uses an intensity threshold.
"""

MODEL_NAMES = {
    "full_image_mobile": "Global MobileNet",
    "patch_mil": "Patch MIL",
}


# Source classifier, localisation operator, and variant for each metric key.
METHOD_NAMES = {
    "mobile": ("full_image_mobile", "Grad-CAM", "96/255"),
    "mobile_top5": ("full_image_mobile", "Grad-CAM", "5%"),
    "ssplain": ("full_image_mobile", "SSplain-0", "5%"),
    "mil_ssplain": ("patch_mil", "SSplain-0", "5%"),
    "top8_boxes": ("patch_mil", "top-8", "boxes"),
    "top8": ("patch_mil", "top-8", "wavelet"),
    "ilp": ("patch_mil", "Graph MILP", "base"),
    "current": ("patch_mil", "Graph MILP", "extended"),
    "milp_budget_2.5": ("patch_mil", "Graph MILP", "2.5%"),
    "milp_fixed_eight_2.5": ("patch_mil", "Graph MILP", "≤8 boxes, 2.5%"),
    "greedy_budget_2.5": ("patch_mil", "Graph greedy", "MILP length, 2.5%"),
    "greedy_fixed_eight_2.5": ("patch_mil", "Graph greedy", "≤8 boxes, 2.5%"),
}


def method_label(key: str) -> str:
    if key in MODEL_NAMES:
        return MODEL_NAMES[key]
    model, operator, variant = METHOD_NAMES[key]
    return f"{MODEL_NAMES[model]} + {operator} ({variant})"


def method_labels(keys) -> dict[str, str]:
    return {key: method_label(key) for key in keys}


def method_sources(keys) -> dict[str, str]:
    """Return the source classifier ID separately from the presentation label."""
    return {key: METHOD_NAMES[key][0] for key in keys}
