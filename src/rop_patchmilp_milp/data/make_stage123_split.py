"""Make a new five-bin, patient-disjoint ROP-VL Normal vs ROP 1--3 split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

SPLIT = Path(os.environ.get("ROP_PATCHMILP_MILP_SPLIT", "configs/rop_stage123_splits.json"))
STUDY_SHA256 = "492b751b8f4c18eba131fba7fc6ddc5f4b169c3abd7346442768f0a1f16a26de"

DIAGNOSES = ("Normal", "Stage 1 ROP", "Stage 2 ROP", "Stage 3 ROP")
SEED = 20261124
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
TIMKOVIC_NAME = re.compile(
    r"^(?P<patient>\d+)_.*_DG(?P<diagnosis>\d+)_.*_D(?P<device>\d+)_S\d+_\d+$"
)


def scan(data_root: Path) -> list[dict]:
    base = data_root / "ROP-VL" / "images"
    if not base.is_dir():
        raise FileNotFoundError(base)
    rows = []
    for diagnosis in DIAGNOSES:
        directory = base / diagnosis
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for image in sorted(directory.iterdir()):
            if (
                not image.is_file()
                or image.name.startswith(".")
                or image.suffix.lower() not in EXTENSIONS
            ):
                continue
            patient = image.stem.split("_", 1)[0]
            if not patient.isdigit():
                raise ValueError(f"Cannot read ROP-VL patient ID: {image}")
            rows.append(
                {
                    "source": "ROP-VL",
                    "patient_id": patient,
                    "patient_key": f"ROP-VL:{patient}",
                    "diagnosis": diagnosis,
                    "label": int(diagnosis != "Normal"),
                    "image": image.relative_to(data_root).as_posix(),
                }
            )
    if not rows:
        raise ValueError("No eligible ROP-VL images")
    return rows


def scan_external_normal(data_root: Path) -> list[dict]:
    """Timkovic DG0 is a separate, normal-only external test cohort."""
    base = data_root / "timkovic" / "images"
    if not base.is_dir():
        raise FileNotFoundError(base)
    rows = []
    diagnoses_by_patient: dict[str, set[int]] = {}
    for image in sorted(base.iterdir()):
        if (
            not image.is_file()
            or image.name.startswith(".")
            or image.suffix.lower() not in EXTENSIONS
        ):
            continue
        match = TIMKOVIC_NAME.match(image.stem)
        if match is None:
            raise ValueError(f"Cannot read Timkovic metadata: {image}")
        patient = match["patient"]
        diagnosis = int(match["diagnosis"])
        diagnoses_by_patient.setdefault(patient, set()).add(diagnosis)
        if diagnosis != 0:
            continue
        rows.append(
            {
                "source": "timkovic",
                "patient_id": patient,
                "patient_key": f"timkovic:{patient}",
                "diagnosis": "DG0",
                "device": f"D{match['device']}",
                "label": 0,
                "image": image.relative_to(data_root).as_posix(),
            }
        )
    if not rows:
        raise ValueError("No Timkovic DG0 images")
    for row in rows:
        row["mixed_patient_history"] = len(diagnoses_by_patient[row["patient_id"]]) > 1
    return rows


def make_split(data_root: Path) -> dict:
    rows = scan(data_root)
    external = scan_external_normal(data_root)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    labels = [DIAGNOSES.index(r["diagnosis"]) for r in rows]
    patients = [r["patient_key"] for r in rows]
    for bin_id, (_, selected) in enumerate(cv.split(rows, labels, patients)):
        for index in selected:
            rows[index]["bin"] = bin_id
    by_patient = {}
    for row in rows:
        previous = by_patient.setdefault(row["patient_key"], row["bin"])
        if previous != row["bin"]:
            raise AssertionError(f"Patient in multiple bins: {row['patient_key']}")
    folds = [
        {
            "fold": i,
            "train_bins": [b for b in range(4) if b != i],
            "validation_bin": i,
            "test_bin": 4,
        }
        for i in range(4)
    ]
    summary = []
    for bin_id in range(5):
        subset = [r for r in rows if r["bin"] == bin_id]
        summary.append(
            {
                "bin": bin_id,
                "images": len(subset),
                "patients": len({r["patient_key"] for r in subset}),
                "by_diagnosis": dict(Counter(r["diagnosis"] for r in subset)),
            }
        )
    return {
        "schema_version": 4,
        "task": "ropvl_normal_vs_rop_stage_1_to_3",
        "seed": SEED,
        "split_method": "StratifiedGroupKFold by diagnosis and patient_id",
        "path_base": "data_root",
        "test_bin": 4,
        "folds": folds,
        "bin_summary": summary,
        "samples": rows,
        "external_normal_test": external,
        "external_normal_test_summary": {
            "images": len(external),
            "patients": len({r["patient_key"] for r in external}),
            "mixed_history_images": sum(r["mixed_patient_history"] for r in external),
            "mixed_history_patients": len(
                {r["patient_key"] for r in external if r["mixed_patient_history"]}
            ),
            "by_device": dict(Counter(r["device"] for r in external)),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=SPLIT)
    p.add_argument(
        "--verify-study",
        action="store_true",
        help="Require the exact study manifest before writing.",
    )
    a = p.parse_args()
    result = make_split(a.data_root)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    content = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    if a.verify_study and digest != STUDY_SHA256:
        p.error(
            "Manifest does not match the study. Check the source files and use scikit-learn 1.8.0."
        )
    if a.output.exists() and a.output.read_bytes() != content:
        p.error("Refusing to overwrite a different manifest. Choose a new --output path.")
    a.output.write_bytes(content)
    print(f"Manifest SHA-256: {digest}")
    print(
        f"Saved {a.output}: {len(result['samples'])} images, "
        f"{len({r['patient_key'] for r in result['samples']})} patients; "
        f"{len(result['external_normal_test'])} external DG0 images"
    )
    for row in result["bin_summary"]:
        print(row)


if __name__ == "__main__":
    main()
