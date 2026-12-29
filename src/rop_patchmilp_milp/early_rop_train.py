"""Train one fold of a four-channel classifier with image-level Normal/ROP labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .early_rop_data import RetinaDataset, collate
from .early_rop_geometry import VERSION as GRID_VERSION
from .early_rop_model import MobileNetV3Small, PatchMIL
from .early_rop_precompute import SPLIT, WAVELET_VERSION, audit
from .early_rop_report import (
    metrics,
    predict,
    report,
    threshold_by_balanced_accuracy,
)

MODELS = {"mobile": MobileNetV3Small, "mil": PatchMIL}


def train(a: argparse.Namespace) -> None:
    model_type = MODELS[a.variant]
    input_variant = "mil" if a.variant == "mil" else "mobile"
    if min(a.epochs, a.patience, a.batch_size) < 1 or a.workers < 0:
        raise ValueError("Invalid training configuration")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if a.split.resolve() != SPLIT.resolve():
        raise ValueError("This run requires the frozen audited split")
    seed = a.seed + a.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if a.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    split = json.loads(a.split.read_text())
    if split["task"] != "ropvl_normal_vs_rop_stage_1_to_3":
        raise ValueError("Wrong classification task")
    fold = next((f for f in split["folds"] if f["fold"] == a.fold), None)
    if fold is None:
        raise ValueError("Expected one of four validation folds")
    audit(a.data_root, check_cache=False)
    train_rows = [r for r in split["samples"] if r["bin"] in fold["train_bins"]]
    val_rows = [r for r in split["samples"] if r["bin"] == fold["validation_bin"]]
    test_rows = [r for r in split["samples"] if r["bin"] == fold["test_bin"]]
    external_rows = split["external_normal_test"]
    groups = [
        {r["patient_key"] for r in rows}
        for rows in (train_rows, val_rows, test_rows, external_rows)
    ]
    if any(groups[i] & groups[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("Patient leakage between cohorts")

    def loader(rows: list[dict], *, augment: bool = False, shuffle: bool = False):
        return DataLoader(
            RetinaDataset(a.data_root, rows, input_variant, augment),
            batch_size=a.batch_size,
            shuffle=shuffle,
            num_workers=a.workers,
            collate_fn=collate,
            persistent_workers=a.workers > 0,
            pin_memory=a.device == "cuda",
        )

    train_loader = loader(train_rows, augment=True, shuffle=True)
    val_loader = loader(val_rows)
    model = model_type().to(a.device)
    backbone = [p for p in model.features.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": a.backbone_lr}, {"params": head, "lr": a.lr}],
        weight_decay=a.weight_decay,
    )
    positive = sum(r["label"] for r in train_rows)
    negative = len(train_rows) - positive
    if min(positive, negative) == 0:
        raise ValueError("Training requires both classes")
    pos_weight = torch.tensor(negative / positive, device=a.device)
    destination = a.output_root / a.variant / f"fold_{a.fold}"
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "best.pth"
    if checkpoint.exists() or (destination / "results.json").exists():
        raise FileExistsError(f"Existing fold results in {destination}")
    split_hash = hashlib.sha256(a.split.read_bytes()).hexdigest()
    history: list[dict] = []
    best_auc, best_epoch, unimproved = -1.0, 0, 0
    print(
        f"Model={a.variant}, fold={a.fold}, train={len(train_rows)}, "
        f"val={len(val_rows)}, heldout_test={len(test_rows)}, "
        f"external_normal_test={len(external_rows)}, "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}, "
        f"epochs={a.epochs}, patience={a.patience}, "
        f"batch={a.batch_size}, device={a.device}, grid={GRID_VERSION}, "
        f"wavelet={WAVELET_VERSION}",
        flush=True,
    )
    for epoch in range(1, a.epochs + 1):
        start = time.monotonic()
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            truth = torch.tensor(
                [r["label"] for r in batch["record"]], dtype=torch.float32, device=a.device
            )
            optimizer.zero_grad(set_to_none=True)
            output = (
                model(batch)
                if a.variant == "mil"
                else model(batch["image"].to(a.device, non_blocking=True))
            )
            loss = F.binary_cross_entropy_with_logits(output["fused"], truth, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(truth)
        validation = predict(model, val_loader, a.device, a.variant)
        threshold = threshold_by_balanced_accuracy(validation)
        values = metrics(validation, threshold)
        auc = values["auroc"]
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_rows),
            "val_auroc": auc,
            "val_cross_entropy": values["cross_entropy"],
            "val_f1": values["f1"],
            "val_sensitivity": values["sensitivity"],
            "val_specificity": values["specificity"],
            "val_threshold": threshold,
            "seconds": time.monotonic() - start,
        }
        history.append(record)
        print(
            f"Epoch {epoch}: train_loss={record['train_loss']:.5f}, "
            f"val_loss={record['val_cross_entropy']:.5f}, "
            f"val_AUROC={auc:.4f}, val_F1={record['val_f1']:.4f}, "
            f"val_sensitivity={record['val_sensitivity']:.4f}, "
            f"val_specificity={record['val_specificity']:.4f}, "
            f"threshold={threshold:.5f}, seconds={record['seconds']:.1f}\n",
            flush=True,
        )
        if auc > best_auc + 1e-6:
            best_auc, best_epoch, unimproved = auc, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "variant": a.variant,
                    "epoch": epoch,
                    "fold": a.fold,
                    "split_sha256": split_hash,
                    "grid_version": GRID_VERSION,
                    "wavelet_version": WAVELET_VERSION,
                },
                checkpoint,
            )
            print(f"Saved {checkpoint} (validation AUROC={auc:.4f})\n", flush=True)
        else:
            unimproved += 1
            if unimproved >= a.patience:
                print(
                    f"Early stop after {a.patience} epochs without validation "
                    f"AUROC improvement; best epoch={best_epoch}\n",
                    flush=True,
                )
                break

    state = torch.load(checkpoint, map_location=a.device, weights_only=True)
    model.load_state_dict(state["model"])
    validation = predict(model, val_loader, a.device, a.variant, explain=a.variant == "mil")
    threshold = threshold_by_balanced_accuracy(validation)
    training = predict(model, loader(train_rows), a.device, a.variant)
    testing = predict(model, loader(test_rows), a.device, a.variant, explain=a.variant == "mil")
    result = {
        "schema_version": 2,
        "task": split["task"],
        "variant": a.variant,
        "fold": a.fold,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "early_stop_patience": a.patience,
        "selection_metric": "validation_image_AUROC",
        "threshold_rule": "maximize_validation_balanced_accuracy",
        "threshold": threshold,
        "split_sha256": split_hash,
        "grid_version": GRID_VERSION,
        "wavelet_version": WAVELET_VERSION,
        "channel_order": ["R", "G", "B", "wavelet_dark_coarse_mean"],
        "history": history,
        "train": report(training, threshold),
        "validation": report(validation, threshold),
        "testing": report(testing, threshold),
    }
    (destination / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        key: result[key]
        for key in (
            "schema_version",
            "task",
            "variant",
            "fold",
            "best_epoch",
            "threshold",
            "split_sha256",
            "grid_version",
            "wavelet_version",
            "channel_order",
        )
    }
    summary.update({part: result[part]["overall"] for part in ("train", "validation", "testing")})
    summary["testing_stage_sensitivity"] = result["testing"]["rop_sensitivity_by_stage"]
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Final held-out test: AUROC={summary['testing']['auroc']:.4f}, "
        f"F1={summary['testing']['f1']:.4f}; {destination}",
        flush=True,
    )


def training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output-root", type=Path, default=Path("runs/classification"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser


def main() -> None:
    parser = training_parser()
    parser.add_argument("--variant", choices=MODELS, required=True)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 2 if args.variant == "mil" else 4
    train(args)


if __name__ == "__main__":
    main()
