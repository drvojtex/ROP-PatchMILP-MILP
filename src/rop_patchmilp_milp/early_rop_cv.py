"""Select one outer-test checkpoint per model, then evaluate Timkovic DG0."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.utils.data import DataLoader

from .early_rop_data import RetinaDataset, collate
from .early_rop_geometry import VERSION as GRID_VERSION
from .early_rop_model import MobileNetV3Small, PatchMIL
from .early_rop_precompute import SPLIT, WAVELET_VERSION
from .early_rop_report import external_normal_report, predict

MODELS = {"mobile": MobileNetV3Small, "mil": PatchMIL}
FOLDS = range(4)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_checkpoint(state: dict, variant: str, fold: int, split_hash: str) -> None:
    expected = dict(
        variant=variant,
        fold=fold,
        split_sha256=split_hash,
        wavelet_version=WAVELET_VERSION,
        grid_version=GRID_VERSION,
    )
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Checkpoint or report metadata mismatch for {variant} fold {fold}")


def choose(root: Path) -> dict:
    split_hash = sha256(SPLIT)
    split = json.loads(SPLIT.read_text())
    expected_ids = {r["image"] for r in split["samples"] if r["bin"] == 4}
    output = {}
    for variant in MODELS:
        folds = []
        for fold in FOLDS:
            relative = Path(variant) / f"fold_{fold}"
            result = json.loads((root / relative / "results.json").read_text())
            verify_checkpoint(result, variant, fold, split_hash)
            checkpoint = relative / "best.pth"
            state = torch.load(root / checkpoint, weights_only=True, map_location="cpu")
            verify_checkpoint(state, variant, fold, split_hash)
            if state["epoch"] != result["best_epoch"] or "external_normal_test" in result:
                raise ValueError(f"Unexpected training result for {variant} fold {fold}")
            records = result["testing"]["image_predictions"]
            if len(records) != len(expected_ids) or {r["image"] for r in records} != expected_ids:
                raise ValueError(f"Wrong fixed test set for {variant} fold {fold}")
            testing = result["testing"]["overall"]
            validation = result["validation"]["overall"]
            if (
                not np.isfinite(testing["auroc"])
                or not 0 <= result["threshold"] <= 1
                or result["threshold"] != validation["threshold"]
                or result["threshold"] != testing["threshold"]
            ):
                raise ValueError(f"Invalid AUROC or threshold for {variant} fold {fold}")
            folds.append(
                dict(
                    fold=fold,
                    epoch=state["epoch"],
                    threshold=result["threshold"],
                    checkpoint=checkpoint.as_posix(),
                    checkpoint_sha256=sha256(root / checkpoint),
                    testing=testing,
                    validation=validation,
                    testing_sensitivity_by_stage=result["testing"]["rop_sensitivity_by_stage"],
                )
            )
        selected = max(folds, key=lambda row: (row["testing"]["auroc"], -row["fold"]))
        keys = ("auroc", "auprc", "sensitivity", "specificity", "balanced_accuracy", "f1")
        summary = {
            key: dict(
                mean=mean(f["testing"][key] for f in folds),
                sd=stdev(f["testing"][key] for f in folds),
            )
            for key in keys
        }
        output[variant] = dict(folds=folds, selected=selected, testing_descriptive=summary)
        print(
            f"{variant}: fold {selected['fold']}, epoch {selected['epoch']}, "
            f"ROP-VL test AUROC={selected['testing']['auroc']:.5f}",
            flush=True,
        )
    return dict(
        schema_version=1,
        split_sha256=split_hash,
        ropvl_fixed_test_bin=4,
        epoch_selection="validation AUROC (minimum improvement 1e-6)",
        threshold_selection="validation balanced accuracy",
        external_model_selection="largest ROP-VL fixed-test image AUROC; exact ties use lowest fold",
        fixed_test_used_for_external_model_selection=True,
        interpretation="Fold means and SD are descriptive on one shared fixed test bin. "
        "The selected fold's ROP-VL score is conditional on test-based selection.",
        models=output,
    )


def load_selected(root: Path, variant: str, device: str = "cpu"):
    selection = json.loads((root / "selection.json").read_text())
    selected = selection["models"][variant]["selected"]
    if (
        selected["fold"] not in FOLDS
        or selected["checkpoint"] != f"{variant}/fold_{selected['fold']}/best.pth"
    ):
        raise ValueError("Unexpected checkpoint path")
    path = root / selected["checkpoint"]
    if sha256(path) != selected["checkpoint_sha256"] or selection["split_sha256"] != sha256(SPLIT):
        raise ValueError(f"Selected {variant} checkpoint or split changed")
    state = torch.load(path, weights_only=True, map_location="cpu")
    verify_checkpoint(state, variant, selected["fold"], selection["split_sha256"])
    if state["epoch"] != selected["epoch"]:
        raise ValueError(f"Selected epoch mismatch for {variant}")
    model = MODELS[variant]().eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    return model.to(device), selected


def evaluate_external(classification_root, data_root, device, workers):
    rows = json.loads(SPLIT.read_text())["external_normal_test"]
    output = {}
    for variant in MODELS:
        model, selected = load_selected(classification_root, variant, device=device)
        loader = DataLoader(
            RetinaDataset(data_root, rows, variant),
            shuffle=False,
            batch_size=2 if variant == "mil" else 4,
            num_workers=workers,
            collate_fn=collate,
            pin_memory=device == "cuda",
        )
        predictions = predict(model, loader, device, variant)
        output[variant] = dict(
            selected=selected, **external_normal_report(predictions, selected["threshold"])
        )
        print(f"{variant} Timkovic: {output[variant]['overall']}", flush=True)
    return dict(schema_version=1, cohort="Timkovic DG0 held-out", models=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/classification"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    write_json(args.root / "selection.json", choose(args.root))
    write_json(
        args.root / "timkovic.json",
        evaluate_external(args.root, args.data_root, args.device, args.workers),
    )


if __name__ == "__main__":
    main()
