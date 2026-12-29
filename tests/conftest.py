"""Synthetic data and local, randomly initialised torchvision weights."""

import hashlib

import cv2
import numpy as np
import pytest
import torch
from torchvision.models import mobilenet_v3_small

from rop_patchmilp_milp import early_rop_model, weights
from rop_patchmilp_milp import early_rop_precompute as cache
from rop_patchmilp_milp.data.make_stage123_split import main as split_cli


@pytest.fixture(scope="session", autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def initial_weights(tmp_path, monkeypatch):
    path = tmp_path / "initial.pth"
    torch.manual_seed(17)
    torch.save(mobilenet_v3_small(weights=None).state_dict(), path)
    monkeypatch.setattr(early_rop_model, "MOBILE_WEIGHTS", path)
    monkeypatch.setattr(weights, "MOBILE_WEIGHTS", path)
    monkeypatch.setattr(weights, "MOBILE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.fixture
def retina():
    rgb = np.zeros((720, 720, 3), np.uint8)
    cv2.circle(rgb, (360, 360), 310, (150, 80, 40), -1)
    cv2.line(rgb, (200, 350), (520, 350), (180, 160, 40), 6)
    return rgb


@pytest.fixture
def cohort(tmp_path, monkeypatch, retina):
    root = tmp_path / "inputs"
    source = root / "ROP-VL" / "images"
    for j, diagnosis in enumerate(("Normal", "Stage 1 ROP", "Stage 2 ROP", "Stage 3 ROP")):
        folder = source / diagnosis
        folder.mkdir(parents=True)
        for patient in range(5):
            for eye in ["a", "b"]:
                name = f"{j * 10 + patient}_{eye}.png"
                rgb = np.roll(retina, 20 * j + patient, axis=0)
                assert cv2.imwrite(str(folder / name), rgb[..., ::-1])
    (source / "Normal" / "._0_a.png").write_bytes(b"ignored")
    (source / "Stage 4 ROP").mkdir()
    (source / "Stage 4 ROP" / "0.png").touch()
    external = root / "timkovic" / "images"
    external.mkdir(parents=True)
    for name in ("1_X_DG0_X_D1_S1_1.png", "1_X_DG2_X_D1_S1_2.png", "2_X_DG0_X_D2_S1_1.png"):
        assert cv2.imwrite(str(external / name), retina[..., ::-1])
    manifest = tmp_path / "split.json"
    monkeypatch.setattr(cache, "SPLIT", manifest)
    monkeypatch.setattr("sys.argv", ["split", "--data-root", str(root), "--output", str(manifest)])
    split_cli()
    return root, manifest
