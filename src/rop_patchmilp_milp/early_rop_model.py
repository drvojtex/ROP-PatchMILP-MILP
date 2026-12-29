"""Four-channel MobileNetV3-Small for full-image and patch MIL classification."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .early_rop_geometry import PATCH

MOBILE_WEIGHTS = Path(
    os.environ.get("ROP_PATCHMILP_MILP_WEIGHTS", "weights/mobilenet_v3_small_imagenet.pth")
)
MOBILE_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def _four_channel_stem(features: nn.Sequential) -> nn.Conv2d:
    """Copy RGB filters and zero-initialize the added wavelet filter.

    An all-zero fourth filter gives exactly the original RGB stem output at
    initialization. The new filter is trainable, as are the RGB stem weights.
    """
    old = features[0][0]
    if not isinstance(old, nn.Conv2d) or old.in_channels != 3:
        raise TypeError("Expected three-channel torchvision convolutional stem")
    new = nn.Conv2d(
        4,
        old.out_channels,
        old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
        padding_mode=old.padding_mode,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    features[0][0] = new
    return new


def _backbone() -> nn.Sequential:
    """Load verified weights and keep the first four blocks frozen except the stem."""
    from torchvision.models import mobilenet_v3_small

    from .weights import verify

    verify(MOBILE_WEIGHTS)
    net = mobilenet_v3_small(weights=None)
    net.load_state_dict(
        torch.load(MOBILE_WEIGHTS, map_location="cpu", weights_only=True), strict=True
    )
    features = net.features
    stem = _four_channel_stem(features)
    for block in list(features)[:4]:
        block.requires_grad_(False)
    stem.requires_grad_(True)
    return features


class _FrozenBatchNormMixin:
    def train(self, mode: bool = True):
        super().train(mode)
        for layer in self.features.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self


class MobileNetV3Small(_FrozenBatchNormMixin, nn.Module):
    """Full-image baseline with the same backbone and pooling as patch MIL."""

    def __init__(self):
        super().__init__()
        self.features = _backbone()
        self.head = nn.Sequential(
            nn.Linear(576 * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, image: torch.Tensor, explain: bool = False) -> dict:
        if image.shape[1] != 4:
            raise ValueError("MobileNet expects RGB plus one wavelet channel")
        features = self.features(image)
        pooled = torch.cat(
            (F.adaptive_avg_pool2d(features, 1), F.adaptive_max_pool2d(features, 1)), dim=1
        ).flatten(1)
        return {"fused": self.head(pooled).squeeze(1)}


class PatchMIL(_FrozenBatchNormMixin, nn.Module):
    """Score overlapping patches and pool up to eight logits for image-level supervision."""

    def __init__(self):
        super().__init__()
        self.features = _backbone()
        self.patch_head = nn.Sequential(
            nn.Linear(576 * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        self.image_bias = nn.Parameter(torch.tensor(0.0))
        self.topk = 8
        self.explanation_topk = 12
        self.temperature = 0.2

    def forward(self, batch: dict, explain: bool = False) -> dict:
        logits, explanations = [], []
        for patches, positions in zip(batch["patches"], batch["positions"], strict=True):
            if len(patches) == 0 or len(patches) != len(positions):
                raise ValueError("Expected one position per patch in a nonempty bag")
            x = patches.to(self.image_bias.device, non_blocking=True)
            if x.shape[1] != 4:
                raise ValueError("MIL patches must contain RGB plus wavelet")
            features = self.features(x)
            pooled = torch.cat(
                (F.adaptive_avg_pool2d(features, 1), F.adaptive_max_pool2d(features, 1)), dim=1
            ).flatten(1)
            scores = self.patch_head(pooled).squeeze(1)
            k = min(self.topk, len(scores))
            strongest, _ = scores.topk(k)
            logit = self.image_bias + self.temperature * (
                torch.logsumexp(strongest / self.temperature, dim=0) - math.log(k)
            )
            logits.append(logit)
            if explain:
                count = min(self.explanation_topk, len(scores))
                values, indices = scores.topk(count)
                weights = torch.softmax(values[:k] / self.temperature, dim=0)
                explanations.append(
                    {
                        "method": "top8_patch_mil",
                        "patch_size": PATCH,
                        "anchor_count": len(scores),
                        "aggregation_topk": k,
                        "display_topk": count,
                        "top_patches": [
                            {
                                "anchor_index": int(index),
                                "center_xy": list(map(int, positions[int(index)])),
                                "patch_logit": float(values[rank].detach()),
                                "used_in_aggregation": rank < k,
                                "weight_within_top8": (
                                    float(weights[rank].detach()) if rank < k else 0.0
                                ),
                            }
                            for rank, index in enumerate(indices.tolist())
                        ],
                    }
                )
        result = {"fused": torch.stack(logits)}
        if explain:
            result["explanations"] = explanations
        return result
