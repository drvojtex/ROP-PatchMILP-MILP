"""Image and patient level reports for matched early-ROP classifiers."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)


def metrics(records: list[dict], threshold: float) -> dict:
    y = np.asarray([r["label"] for r in records], np.int8)
    p = np.asarray([r["prob_rop"] for r in records], np.float64)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "images": len(y),
        "patients": len({r["patient_key"] for r in records}),
        "normal_images": int((y == 0).sum()),
        "rop_images": int((y == 1).sum()),
        "threshold": float(threshold),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "accuracy": float((tp + tn) / len(y)),
        "balanced_accuracy": float((sensitivity + specificity) / 2)
        if sensitivity is not None and specificity is not None
        else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "cross_entropy": float(
            -np.mean(
                y * np.log(np.clip(p, 1e-7, 1 - 1e-7))
                + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1 - 1e-7))
            )
        ),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
    }


def threshold_by_balanced_accuracy(records: list[dict]) -> float:
    y = np.asarray([r["label"] for r in records])
    p = np.asarray([r["prob_rop"] for r in records])
    if set(y) != {0, 1}:
        raise ValueError("Validation must contain normal and ROP")
    candidates = np.r_[0.0, np.unique(p), 1.0]
    return float(
        max(
            candidates,
            key=lambda t: (((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2, -abs(t - 0.5)),
        )
    )


def report(records: list[dict], threshold: float) -> dict:
    patients = defaultdict(list)
    for r in records:
        patients[r["patient_key"]].append(r)
    per_patient = [
        {
            "patient_key": key,
            "image_count": len(values),
            "labels_present": sorted({r["label"] for r in values}),
            "true_any_rop": int(any(r["label"] for r in values)),
            "prob_mean": float(np.mean([r["prob_rop"] for r in values])),
            "prob_max": float(max(r["prob_rop"] for r in values)),
            "pred_any_rop_max": int(max(r["prob_rop"] for r in values) >= threshold),
            "image_ids": [r["image"] for r in values],
        }
        for key, values in sorted(patients.items())
    ]
    by_stage = {
        name: float(
            np.mean([r["prob_rop"] >= threshold for r in records if r["diagnosis"] == name])
        )
        for name in sorted({r["diagnosis"] for r in records if r["label"] == 1})
    }
    return {
        "overall": metrics(records, threshold),
        "rop_sensitivity_by_stage": by_stage,
        "image_predictions": records,
        "patient_predictions": per_patient,
    }


def external_normal_report(records: list[dict], threshold: float) -> dict:
    if not records or any(r["source"] != "timkovic" or r["label"] != 0 for r in records):
        raise ValueError("External control must contain Timkovic DG0 images only")
    devices = defaultdict(list)
    for row in records:
        devices[row["device"]].append(row)

    def specificity(rows: list[dict]) -> dict:
        fp = sum(row["prob_rop"] >= threshold for row in rows)
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["patient_key"]].append(row)
        patient_fp = sum(
            any(r["prob_rop"] >= threshold for r in values) for values in grouped.values()
        )
        return {
            "images": len(rows),
            "true_negatives": len(rows) - fp,
            "false_positives": fp,
            "specificity": (len(rows) - fp) / len(rows),
            "patients": len(grouped),
            "false_positive_patients": patient_fp,
            "patient_specificity": 1 - patient_fp / len(grouped),
        }

    patients = defaultdict(list)
    for row in records:
        patients[row["patient_key"]].append(row)
    patient_rows = [
        {
            "patient_key": key,
            "image_count": len(values),
            "prob_max": max(r["prob_rop"] for r in values),
            "pred_any_rop_max": int(any(r["prob_rop"] >= threshold for r in values)),
            "image_ids": [r["image"] for r in values],
        }
        for key, values in sorted(patients.items())
    ]
    pure = [r for r in records if not r["mixed_patient_history"]]
    return {
        "overall": {**specificity(records), "threshold": float(threshold)},
        "by_device": {device: specificity(rows) for device, rows in sorted(devices.items())},
        "pure_dg0_patient_subset": specificity(pure),
        "image_predictions": records,
        "patient_predictions": patient_rows,
    }


@torch.inference_mode()
def predict(model, loader, device: str, variant: str, explain: bool = False) -> list[dict]:
    model.eval()
    output = []
    for batch in loader:
        if variant == "mil":
            result = model(batch, explain=explain)
        else:
            result = model(batch["image"].to(device, non_blocking=True))
        probabilities = torch.sigmoid(result["fused"]).cpu().tolist()
        for i, row in enumerate(batch["record"]):
            item = {
                key: row[key] for key in ("image", "patient_key", "source", "diagnosis", "label")
            }
            if "device" in row:
                item["device"] = row["device"]
            if "mixed_patient_history" in row:
                item["mixed_patient_history"] = row["mixed_patient_history"]
            item["prob_rop"] = float(probabilities[i])
            if explain:
                item["explanation"] = result["explanations"][i]
            output.append(item)
    return output
