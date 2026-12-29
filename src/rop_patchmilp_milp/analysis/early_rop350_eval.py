"""Evaluate weakly supervised lesion localisation and attribution on ROP350.

The selected image classifiers and the input image supply the scores and maps
for mask generation. ROP350 pixel annotations are the evaluation reference.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch

from ..early_rop_cv import load_selected, sha256, write_json
from ..early_rop_geometry import SIZE
from ..early_rop_precompute import load_rgb
from ..mil_graph_explain import region_mask
from ..vessels.support import visible_field
from ..vessels.wavelet_sobel import model_heatmap_from_rgb
from .attribution import (
    CAM_THRESHOLD,
    FRACTION,
    SSPLAIN_COMMIT,
    SSPLAIN_SETTINGS,
    RawMobileNet,
    RawPatchMIL,
    gradcams,
    top_fraction,
)
from .graph_localisation import GRAPH_THRESHOLD, graph_mask_from_boxes, mil_outputs, soft_top8_mask
from .mask_metrics import evaluate_mask
from .path_selection import (
    BUDGETS,
    FIXED_BOX_LIMIT,
    METRICS,
    greedy_path,
    mask_for_budget,
    ranked_pixels,
    summarize_pair,
)
from .rop_method_labels import method_labels, method_sources
from .ssplain_vendor import ssplain

LESION_TYPES = {64: "line", 128: "ridge", 192: "fiber", 255: "retinal_detachment"}
EXPECTED_COUNTS = {
    "train": {"line": 80, "ridge": 80, "fiber": 80, "retinal_detachment": 40},
    "test": {"line": 20, "ridge": 20, "fiber": 20, "retinal_detachment": 10},
}
SCHEMA_VERSION = 1


def dataset_cases(root: Path) -> list[tuple[str, str]]:
    cases = []
    for split, counts in EXPECTED_COUNTS.items():
        images = sorted(p.name for p in (root / "images" / split).glob("IMAGES_*.png"))
        labels = sorted(p.name for p in (root / "labels" / split).glob("IMAGES_*.png"))
        if len(images) != sum(counts.values()) or images != labels:
            raise ValueError(
                f"Expected {sum(counts.values())} image/annotation pairs in {root} ({split}); "
                f"found {len(images)} images and {len(labels)} annotations"
            )
        cases.extend((split, name) for name in images)
    return cases


def read_lesion(path, shape):
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Unreadable ROP350 annotation: {path}")
    codes = np.unique(raw[raw != 0])
    if len(codes) != 1 or int(codes[0]) not in LESION_TYPES:
        raise ValueError(f"Unexpected ROP350 annotation codes: {path}: {codes}")
    mask = cv2.resize(raw, shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    if not mask.any():
        raise ValueError(f"Annotation disappeared after resize: {path}")
    return mask, LESION_TYPES[int(codes[0])]


def ablation_masks(positions, logits, wave, field, path, solver):
    capped, capped_solver = path, solver
    if len(path) > FIXED_BOX_LIMIT or solver["status"] != 0:
        _, capped, capped_solver = graph_mask_from_boxes(
            positions, logits, wave, field, singleton_trace=True, max_boxes=FIXED_BOX_LIMIT
        )
    choices = {
        "length_matched": (path, greedy_path(positions, logits, len(path)), solver),
        "fixed_eight": (capped, greedy_path(positions, logits, FIXED_BOX_LIMIT), capped_solver),
    }
    budgets = {f"{100 * f:g}": round(int(field.sum()) * f) for f in BUDGETS}
    ranks = {tuple(map(tuple, candidate)) for a, b, _ in choices.values() for candidate in (a, b)}
    ranks = {candidate: ranked_pixels(wave, field, candidate) for candidate in ranks}
    return budgets, {
        key: dict(
            paths=dict(milp=a, greedy=b),
            solver=status,
            masks={
                label: {
                    method: mask_for_budget(ranks[tuple(map(tuple, candidate))], field.shape, count)
                    for method, candidate in (("milp", a), ("greedy", b))
                }
                for label, count in budgets.items()
            },
        )
        for key, (a, b, status) in choices.items()
    }


def evaluate_case(root, split, name, mobile, mil, wrapper_mobile, wrapper_mil, selected):
    rgb = load_rgb(root / "images" / split / name)
    wave = model_heatmap_from_rgb(rgb).astype(np.float16).astype(np.float32)
    field = visible_field(rgb)
    positions, logits, mil_probability = mil_outputs(mil, rgb, wave, field)
    mobile_probability, cams = gradcams(mobile, rgb, wave)
    cam = cams[12][0]
    data = np.dstack((rgb.astype(np.float32) / 255, wave))
    raw = torch.from_numpy(np.ascontiguousarray(data.transpose(2, 0, 1)))
    wrapper_mil.set_field(field)
    attribution = {}
    for variant, wrapper, probability in (
        ("mobile", wrapper_mobile, mobile_probability),
        ("mil", wrapper_mil, mil_probability),
    ):
        with torch.no_grad():
            wrapped = float(wrapper(raw[None]).softmax(dim=1)[0, 1])
        if not np.isclose(wrapped, probability, atol=1e-6, rtol=1e-5):
            raise RuntimeError(f"SSplain wrapper prediction mismatch: {name}, {variant}")
        heat = ssplain(raw, wrapper, **SSPLAIN_SETTINGS).numpy()
        if not np.isfinite(heat).all():
            raise RuntimeError(f"Invalid SSplain map: {name}, {variant}")
        attribution[variant] = top_fraction(heat, field)

    boxes = region_mask(positions, np.argsort(-logits, kind="stable")[: mil.topk]) & field
    base, path, solver = graph_mask_from_boxes(positions, logits, wave, field, singleton_trace=True)
    extended, _, _, _, extended_path, extended_solver, pair = soft_top8_mask(
        positions, logits, wave, field, mil.topk, mil.temperature
    )
    budgets, ablation = ablation_masks(positions, logits, wave, field, path, solver)
    masks = dict(
        mobile=field & (np.rint(cam * 255) >= CAM_THRESHOLD),
        mobile_top5=top_fraction(cam, field),
        ssplain=attribution["mobile"],
        mil_ssplain=attribution["mil"],
        top8_boxes=boxes,
        top8=boxes & (np.rint(wave * 255) >= GRAPH_THRESHOLD),
        ilp=base,
        current=extended,
    )
    for key, suffix in (("length_matched", "budget"), ("fixed_eight", "fixed_eight")):
        for method in ("milp", "greedy"):
            masks[f"{method}_{suffix}_2.5"] = ablation[key]["masks"]["2.5"][method]

    lesion, kind = read_lesion(root / "labels" / split / name, field.shape)
    metrics = {key: evaluate_mask(mask, lesion, field) for key, mask in masks.items()}
    serial_ablation = {
        key: dict(
            paths=value["paths"],
            solver=value["solver"],
            metrics={
                label: {
                    method: evaluate_mask(mask, lesion, field) for method, mask in variants.items()
                }
                for label, variants in value["masks"].items()
            },
        )
        for key, value in ablation.items()
    }
    predictions = dict(mobile=mobile_probability, mil=mil_probability)
    record = dict(
        split=split,
        image=name,
        lesion=kind,
        field_pixels=int(field.sum()),
        lesion_pixels=int(lesion.sum()),
        probabilities=predictions,
        predicted_rop={
            variant: score >= selected[variant]["threshold"]
            for variant, score in predictions.items()
        },
        base_path=path,
        base_solver=solver,
        extended_path=extended_path,
        extended_solver=extended_solver,
        secondary_pair=pair,
        budgets=budgets,
        results=metrics,
        **serial_ablation,
    )
    return record, dict(annotation=lesion, field=field, **masks)


def summarise(records):
    result = {}
    for key in records[0]["results"]:
        values = [row["results"][key] for row in records]
        misses = sum(r["sensitivity"] == 0 for r in values)
        result[key] = dict(
            **{k: mean(row[k] for row in values) for k in METRICS},
            missed_lesions=misses,
            missed_fraction=misses / len(values),
        )
    return dict(
        images=len(records),
        rop_detected={k: sum(r["predicted_rop"][k] for r in records) for k in ("mobile", "mil")},
        methods=result,
    )


def collect(output, cases, selection_hash):
    records = []
    for split, name in cases:
        destination = output / "cases" / split / Path(name).with_suffix(".json")
        row = json.loads(destination.read_text())
        if (
            row["selection_sha256"] != selection_hash
            or row["schema_version"] != SCHEMA_VERSION
            or row["image"] != name
            or row["split"] != split
            or not destination.with_suffix(".npz").is_file()
        ):
            raise ValueError(f"Stale or incomplete result: {destination}")
        records.append(row)
    for split, expected in EXPECTED_COUNTS.items():
        counts = Counter(r["lesion"] for r in records if r["split"] == split)
        if counts != expected:
            raise ValueError(f"Unexpected ROP350 lesion distribution for {split}: {counts}")
    groups = {"all350": records}
    for split in EXPECTED_COUNTS:
        groups[split] = [r for r in records if r["split"] == split]
    for kind in LESION_TYPES.values():
        groups[kind] = [r for r in records if r["lesion"] == kind]
    groups["line_ridge"] = [r for r in records if r["lesion"] in ("line", "ridge")]
    for split in EXPECTED_COUNTS:
        for kind in LESION_TYPES.values():
            groups[f"{split}_{kind}"] = [r for r in groups[kind] if r["split"] == split]
    groups["line_ridge_fiber"] = groups["line_ridge"] + groups["fiber"]
    summary = {name: summarise(cohort) for name, cohort in groups.items() if cohort}
    ablations = {
        group: {
            control: {
                cap: summarize_pair(groups[group], control, cap) for cap in records[0]["budgets"]
            }
            for control in ("length_matched", "fixed_eight")
        }
        for group in ("line_ridge_fiber", "line_ridge", "fiber")
    }
    methods = records[0]["results"]
    return dict(
        schema_version=SCHEMA_VERSION,
        selection_sha256=selection_hash,
        target="ROP score on every image, including classifier false negatives",
        scope_note="Both ROP350 source partitions are external to classifier training. "
        "The localisation evaluation reports line, ridge and fiber lesions.",
        mask_archive="cases/<split>/<image-stem>.npz; uint8 np.packbits along width (big endian); "
        "decode with np.unpackbits(array, axis=-1, count=720).",
        ssplain=dict(commit=SSPLAIN_COMMIT, settings=SSPLAIN_SETTINGS, field_cap=FRACTION),
        cam_threshold=CAM_THRESHOLD,
        wavelet_threshold=GRAPH_THRESHOLD,
        method_labels=method_labels(methods),
        method_sources=method_sources(methods),
        paired_ablation_note="Paired bootstraps and sign flips are exploratory, with images as the unit.",
        summary=summary,
        ablation=ablations,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--classification-root", type=Path, default=Path("runs/classification"))
    parser.add_argument("--output", type=Path, default=Path("runs/localisation"))
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--preflight", action="store_true")
    stage.add_argument("--merge", action="store_true")
    stage.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cases = dataset_cases(args.dataset)
    if args.preflight:
        for split, expected in EXPECTED_COUNTS.items():
            counts = Counter(
                read_lesion(args.dataset / "labels" / split / name, (SIZE, SIZE))[1]
                for source, name in cases
                if source == split
            )
            if counts != expected:
                raise ValueError(f"Unexpected ROP350 lesion distribution for {split}: {counts}")
        print(
            f"ROP350 preflight: {len(cases)} image/annotation pairs; localisation imports available.",
            flush=True,
        )
        return
    selection_path = args.classification_root / "selection.json"
    selection_hash = sha256(selection_path)
    if args.merge:
        report = collect(args.output, cases, selection_hash)
        report["selection"] = json.loads(selection_path.read_text())
        write_json(args.output / "rop350.json", report)
        print(f"ROP350 report: {len(report['records'])} images", flush=True)
        return
    if not 0 <= args.shard < args.shards or args.threads < 1:
        parser.error("Invalid shard or thread count")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    mobile, selected_mobile = load_selected(args.classification_root, "mobile")
    mil, selected_mil = load_selected(args.classification_root, "mil")
    selected = dict(mobile=selected_mobile, mil=selected_mil)
    wrapper_mobile = RawMobileNet(mobile).eval()
    wrapper_mil = RawPatchMIL(mil).eval()
    shard = cases[args.shard :: args.shards]
    for index, (split, name) in enumerate(shard, 1):
        destination = args.output / "cases" / split / Path(name).with_suffix(".json")
        if destination.is_file() and destination.with_suffix(".npz").is_file():
            saved = json.loads(destination.read_text())
            if (
                saved.get("selection_sha256") == selection_hash
                and saved.get("schema_version") == SCHEMA_VERSION
            ):
                continue
        row, masks = evaluate_case(
            args.dataset, split, name, mobile, mil, wrapper_mobile, wrapper_mil, selected
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary, **{key: np.packbits(mask, axis=-1) for key, mask in masks.items()}
        )
        temporary.replace(destination.with_suffix(".npz"))
        write_json(
            destination, dict(row, selection_sha256=selection_hash, schema_version=SCHEMA_VERSION)
        )
        print(f"ROP350 {index}/{len(shard)} {split} ({row['lesion']})", flush=True)


if __name__ == "__main__":
    main()
