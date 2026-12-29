"""Matched four-channel full-image and fixed-grid MIL inputs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .early_rop_geometry import SIZE, anchors, crop_patches
from .early_rop_precompute import paths
from .vessels.support import visible_field

MEAN = np.asarray((0.485, 0.456, 0.406, 0.0), np.float32)
STD = np.asarray((0.229, 0.224, 0.225, 1.0), np.float32)


class RetinaDataset(Dataset):
    def __init__(self, root: Path, samples: list[dict], variant: str, augment: bool = False):
        if variant not in {"mobile", "mil"}:
            raise ValueError(variant)
        self.root = Path(root)
        self.samples = list(samples)
        self.variant = variant
        self.augment = augment
        self.positions = anchors()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        row = self.samples[index]
        image_path, wavelet_path = paths(self.root, row)
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(image_path)
        rgb = (
            cv2.cvtColor(
                cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            ).astype(np.float32)
            / 255
        )
        if not wavelet_path.is_file():
            raise FileNotFoundError(wavelet_path)
        wavelet = np.load(wavelet_path, allow_pickle=False).astype(np.float32)
        if (
            wavelet.shape != (SIZE, SIZE)
            or not np.isfinite(wavelet).all()
            or wavelet.min() < 0
            or wavelet.max() > 1
        ):
            raise ValueError(f"Invalid wavelet cache: {wavelet_path}")
        combined = np.concatenate((rgb, wavelet[..., None]), axis=2)
        if self.augment:
            combined = np.rot90(combined, int(np.random.randint(4))).copy()
            combined[..., :3] = np.clip(
                combined[..., :3] * np.random.uniform(0.9, 1.1, (1, 1, 3)), 0, 1
            )
        if self.variant == "mil":
            # A cheap RGB foreground check prevents an anchor from falling on
            # the black camera surround. It is not vessel segmentation.
            field = visible_field(np.rint(combined[..., :3] * 255).astype(np.uint8))
            positions = self.positions[field[self.positions[:, 1], self.positions[:, 0]]]
            if len(positions) == 0:
                raise ValueError(f"No retinal MIL anchors remain: {image_path}")
            patches = crop_patches(combined, positions)
            patches = ((patches - MEAN) / STD).transpose(0, 3, 1, 2)
            return {
                "patches": torch.from_numpy(np.ascontiguousarray(patches)),
                "positions": positions.tolist(),
                "record": row,
            }
        image = ((combined - MEAN) / STD).transpose(2, 0, 1)
        return {"image": torch.from_numpy(np.ascontiguousarray(image)), "record": row}


def collate(items: list[dict]) -> dict:
    if "patches" in items[0]:
        return {
            "patches": [item["patches"] for item in items],
            "positions": [item["positions"] for item in items],
            "record": [item["record"] for item in items],
        }
    return {
        "image": torch.stack([item["image"] for item in items]),
        "record": [item["record"] for item in items],
    }
