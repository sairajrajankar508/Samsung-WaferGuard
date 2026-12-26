"""Grad-CAM on the last residual block.

The classifier is a single linear layer on the globally averaged features, so
``alpha_k = (1/Z) sum_ij dy_c/dA^k_ij = w_ck / Z`` in closed form: no backward pass is needed.
``autograd_cam`` computes the same thing with gradients and is used to test that identity.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from waferguard.config import MAP_SIZE
from waferguard.models.network import WaferNetHybrid


def _upsample(cam: Tensor) -> Tensor:
    cam = F.interpolate(cam[:, None], size=(MAP_SIZE, MAP_SIZE), mode="bilinear",
                        align_corners=False)[:, 0]  # fmt: skip
    return cam / cam.amax(dim=(1, 2), keepdim=True).clamp(min=1e-9)


def class_activation_map(model: WaferNetHybrid, features: Tensor, classes: Tensor) -> Tensor:
    """``features [B,256,8,8]``, ``classes [B]`` -> heat-maps ``[B,64,64]`` in [0, 1]."""
    cells = features.shape[2] * features.shape[3]
    alpha = model.classifier.weight[classes] / cells
    cam = torch.relu(torch.einsum("bk,bkij->bij", alpha, features))
    return _upsample(cam)


def autograd_cam(model: WaferNetHybrid, x: Tensor, classes: Tensor) -> Tensor:
    features, _ = model.encode(x)
    features = features.detach().requires_grad_(True)
    score = model.classifier(features.mean(dim=(2, 3))).gather(1, classes[:, None]).sum()
    (grad,) = torch.autograd.grad(score, features)
    alpha = grad.mean(dim=(2, 3))
    return _upsample(torch.relu(torch.einsum("bk,bkij->bij", alpha, features.detach())))


def peak_coordinates(cam: Tensor, inside: Tensor) -> list[tuple[int, int]]:
    """(row, col) of the hottest die on the wafer."""
    masked = torch.where(inside, cam, torch.full_like(cam, -1.0))
    flat = masked.flatten(1).argmax(dim=1)
    return [(int(i) // MAP_SIZE, int(i) % MAP_SIZE) for i in flat]
