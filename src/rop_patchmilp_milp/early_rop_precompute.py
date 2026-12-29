"""Prepare one aligned wavelet channel for the frozen early-ROP cohorts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .data.make_stage123_split import SPLIT, scan, scan_external_normal
from .early_rop_geometry import SIZE
from .vessels import support, wavelet_sobel

# Preserve the study checkpoint identifier across source-only changes.
# The source digest invalidates caches when preprocessing code changes.
WAVELET_VERSION = "model_wavelet_dark_coarse_equal_v1_548d1e671786c990"
SOURCE_HASH = hashlib.sha256(
    Path(wavelet_sobel.__file__).read_bytes() + Path(support.__file__).read_bytes()
).hexdigest()


def paths(root: Path, row: dict) -> tuple[Path, Path]:
    image = root / row["image"]
    relative = Path(*Path(row["image"]).parts[2:])
    wavelet = root / row["source"] / "wavelet" / relative.with_suffix(".npy")
    return image, wavelet


def rows() -> list[dict]:
    split = json.loads(SPLIT.read_text())
    if (
        split.get("task") != "ropvl_normal_vs_rop_stage_1_to_3"
        or split.get("schema_version") != 4
        or len(split["folds"]) != 4
        or {f["validation_bin"] for f in split["folds"]} != {0, 1, 2, 3}
        or {f["test_bin"] for f in split["folds"]} != {4}
    ):
        raise ValueError("Expected frozen five-bin early-ROP split")
    for fold in split["folds"]:
        index = fold["validation_bin"]
        if fold["fold"] != index or sorted(fold["train_bins"]) != sorted(set(range(4)) - {index}):
            raise ValueError("Invalid training or validation bins")
    samples = split["samples"]
    if {r["bin"] for r in samples} != set(range(5)):
        raise ValueError("Expected five populated bins")
    for row in samples + split["external_normal_test"]:
        path = Path(row["image"])
        if path.is_absolute() or ".." in path.parts or path.parts[:2] != (row["source"], "images"):
            raise ValueError("Unsafe image path in manifest")
    return samples + split["external_normal_test"]


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(
        cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )


def valid_wavelet(image: Path, wavelet: Path) -> bool:
    stamp = wavelet.with_suffix(".json")
    if not image.is_file() or not wavelet.is_file() or not stamp.is_file():
        return False
    try:
        info = json.loads(stamp.read_text())
        source = image.stat()
        if (
            info.get("version") != WAVELET_VERSION
            or info.get("source_sha256") != SOURCE_HASH
            or info.get("source_size") != source.st_size
            or info.get("source_mtime_ns") != source.st_mtime_ns
        ):
            return False
        value = np.load(wavelet, allow_pickle=False, mmap_mode="r")
        return (
            value.shape == (SIZE, SIZE)
            and value.dtype == np.float16
            and np.isfinite(value).all()
            and 0 <= value.min() <= value.max() <= 1
        )
    except (OSError, ValueError, KeyError):
        return False


def shard(root: Path, index: int, total: int) -> None:
    selected = rows()[index::total]
    prepared = 0
    for i, row in enumerate(selected, 1):
        image, wavelet = paths(root, row)
        if not image.is_file():
            raise FileNotFoundError(image)
        if valid_wavelet(image, wavelet):
            continue
        rgb = load_rgb(image)
        cue = wavelet_sobel.model_heatmap_from_rgb(rgb)
        if (
            cue.shape != (SIZE, SIZE)
            or not np.isfinite(cue).all()
            or cue.min() < 0
            or cue.max() > 1
        ):
            raise ValueError(f"Invalid wavelet cue: {image}")
        wavelet.parent.mkdir(parents=True, exist_ok=True)
        temp = wavelet.with_suffix(".tmp.npy")
        np.save(temp, cue.astype(np.float16), allow_pickle=False)
        os.replace(temp, wavelet)
        stamp = wavelet.with_suffix(".json")
        temp_stamp = stamp.with_suffix(".tmp.json")
        source = image.stat()
        temp_stamp.write_text(
            json.dumps(
                {
                    "version": WAVELET_VERSION,
                    "source_sha256": SOURCE_HASH,
                    "source_size": source.st_size,
                    "source_mtime_ns": source.st_mtime_ns,
                }
            )
            + "\n"
        )
        os.replace(temp_stamp, stamp)
        prepared += 1
        if i == 1 or i % 50 == 0 or i == len(selected):
            print(
                f"Shard {index + 1}/{total}: {i}/{len(selected)} generated={prepared}",
                flush=True,
            )
    print(f"Shard {index + 1}/{total}: generated={prepared}, checked={len(selected)}", flush=True)


def audit(root: Path, check_cache: bool = True) -> None:

    split = json.loads(SPLIT.read_text())
    rows()
    samples = split["samples"]
    external = split["external_normal_test"]
    planned = [{k: v for k, v in row.items() if k != "bin"} for row in samples]
    if planned != scan(root) or external != scan_external_normal(root):
        raise ValueError("Frozen ROP-VL or Timkovic cohort differs from current images")
    patient_bins: dict[str, int] = {}
    for row in samples:
        if row["source"] != "ROP-VL" or row["diagnosis"] not in {
            "Normal",
            "Stage 1 ROP",
            "Stage 2 ROP",
            "Stage 3 ROP",
        }:
            raise ValueError("Unexpected source or diagnosis in training cohort")
        old = patient_bins.setdefault(row["patient_key"], row["bin"])
        if old != row["bin"]:
            raise ValueError(f"Patient leakage: {row['patient_key']}")
    if any(
        row["source"] != "timkovic"
        or row["diagnosis"] != "DG0"
        or row["label"] != 0
        or "bin" in row
        for row in external
    ):
        raise ValueError("External cohort must contain only unassigned DG0 images")
    if {row["patient_key"] for row in external} & patient_bins.keys():
        raise ValueError("External patient appears in ROP-VL bins")
    if check_cache:
        for row in samples + external:
            image, wavelet = paths(root, row)
            if not valid_wavelet(image, wavelet):
                raise FileNotFoundError(f"Missing or outdated wavelet cache: {wavelet}")
    print(
        f"Ready: {len(samples)} ROP-VL images in five patient-disjoint bins; "
        f"{len(external)} Timkovic DG0 images; wavelet={WAVELET_VERSION}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--check-manifest", action="store_true")
    args = parser.parse_args()
    if args.check_manifest or args.audit:
        audit(args.data_root, check_cache=not args.check_manifest)
        if args.check_manifest:
            from .weights import MOBILE_WEIGHTS, verify

            verify(MOBILE_WEIGHTS)
            digest = hashlib.sha256(SPLIT.read_bytes()).hexdigest()
            print(f"Manifest SHA-256: {digest}")
    elif args.shard is not None and 0 <= args.shard < args.shards:
        shard(args.data_root, args.shard, args.shards)
    else:
        parser.error("Choose --audit or a valid --shard")


if __name__ == "__main__":
    main()
