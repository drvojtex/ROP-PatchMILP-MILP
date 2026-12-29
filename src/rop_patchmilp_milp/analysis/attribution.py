"""Grad-CAM and SSplain adapters for the two four-channel classifiers."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..early_rop_data import MEAN, STD
from ..early_rop_geometry import PATCH, SIZE, anchors
from ..early_rop_model import MobileNetV3Small, PatchMIL

CAM_THRESHOLD = 96
LAYERS = (3, 6, 9, 12)


def gradcams(model, rgb, wavelet):
    image = np.dstack((rgb.astype(np.float32) / 255, wavelet))
    tensor = torch.from_numpy(
        np.ascontiguousarray(((image - MEAN) / STD).transpose(2, 0, 1)[None])
    ).requires_grad_(True)
    activations = {}
    hooks = [
        model.features[i].register_forward_hook(
            lambda _module, _inputs, output, layer=i: activations.update({layer: output})
        )
        for i in LAYERS
    ]
    try:
        logit = model(tensor)["fused"][0]
        gradients = torch.autograd.grad(logit, tuple(activations[i] for i in LAYERS))
    finally:
        for hook in hooks:
            hook.remove()
    maps = {}
    for i, grad in zip(LAYERS, gradients, strict=True):
        activ = activations[i]
        cam = (activ * grad.mean((-2, -1), keepdim=True)).sum(1).relu()
        cam = (
            F.interpolate(cam[:, None], (SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
            .detach()
            .numpy()
        )
        cam /= max(float(cam.max()), 1e-12)
        maps[i] = cam, list(activ.shape[-2:])
    return float(logit.detach().sigmoid()), maps


SSPLAIN_COMMIT = "9171adc993424d795bf6597079a7dce21a6503a6"

SSPLAIN_SETTINGS = dict(
    label=1,
    sparsity=2.0,
    max_iteration=50,
    grad_steps=1,
    admm_lr=0.01,
    rho=0.01,
    lambda_tv=1e-5,
    mask_init="normalized",
    s1="l0",
    use_s0=True,
)

FRACTION = 0.05


class RawMobileNet(nn.Module):
    """Expose two logits with the same positive-class probability as the saved model."""

    def __init__(self, model: MobileNetV3Small):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 4, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 4, 1, 1))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        logit = self.model((raw - self.mean) / self.std)["fused"]
        return torch.stack((torch.zeros_like(logit), logit), dim=1)


def top_fraction(values, field):
    """Rank positive scores within the field using an independent field-area budget."""
    count = round(np.count_nonzero(field) * FRACTION)
    candidates = np.flatnonzero(field & (values > 0))
    rank = np.argsort(-values.ravel()[candidates], kind="stable")[:count]
    result = np.zeros(values.shape, dtype=bool)
    result.flat[candidates[rank]] = True
    return result


class RawPatchMIL(RawMobileNet):
    """Read the native MIL crops from the input while keeping original centers fixed."""

    def __init__(self, model: PatchMIL):
        super().__init__(model)

    def set_field(self, field: np.ndarray) -> None:
        positions = anchors()
        positions = positions[field[positions[:, 1], positions[:, 0]]]
        if not len(positions):
            raise ValueError("No retinal anchors in original input")
        self.positions = positions.tolist()
        centers = torch.as_tensor(positions, dtype=torch.long)
        offsets = torch.arange(PATCH) - PATCH // 2
        self.rows = centers[:, 1, None, None] + offsets[None, :, None]
        self.cols = centers[:, 0, None, None] + offsets[None, None, :]

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        crops = (
            ((raw - self.mean) / self.std)[0, :, self.rows, self.cols]
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        batch = {"patches": [crops], "positions": [self.positions]}
        if torch.is_grad_enabled():
            # MIL differentiates through the current top-k logits only. Rank all
            # crops again after each perturbation and retain gradients for those k.
            with torch.no_grad():
                full_output = self.model(batch, explain=True)
            ranking = full_output["explanations"][0]["top_patches"]
            selected = [p["anchor_index"] for p in ranking if p["used_in_aggregation"]]
            batch = {
                "patches": [crops[selected]],
                "positions": [[self.positions[i] for i in selected]],
            }
            selected_logit = self.model(batch)["fused"]
            # Preserve the full-batch value despite rounding in a smaller batch.
            logit = full_output["fused"] + (selected_logit - selected_logit.detach())
        else:
            logit = self.model(batch)["fused"]
        return torch.stack((torch.zeros_like(logit), logit), dim=1)
