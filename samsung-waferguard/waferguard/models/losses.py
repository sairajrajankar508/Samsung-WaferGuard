"""Focal loss and the wafer-masked reconstruction loss."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def inverse_sqrt_alpha(counts: Tensor) -> Tensor:
    """Per-class alpha proportional to 1/sqrt(frequency), normalised to mean 1."""
    alpha = 1.0 / torch.sqrt(counts.float().clamp(min=1))
    return alpha * len(alpha) / alpha.sum()


class FocalLoss(nn.Module):
    alpha: Tensor | None

    def __init__(self, gamma: float = 2.0, alpha: Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        log_p = torch.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        log_p = log_p.clamp(min=-30.0)
        loss = -((1 - log_p.exp()).clamp(min=0) ** self.gamma) * log_p
        if self.alpha is None:
            return loss.mean()
        weight = self.alpha[target]
        # same normalisation as F.cross_entropy(weight=...), so gamma=0 is exactly weighted CE
        return (loss * weight).sum() / weight.sum()


def masked_recon_error(recon: Tensor, x: Tensor) -> Tensor:
    """Per-wafer MSE over pass/fail channels, counting only pixels inside the wafer."""
    target = x[:, :2]
    inside = (target.sum(dim=1, keepdim=True) > 0).float()
    squared = ((recon - target) ** 2 * inside).sum(dim=(1, 2, 3))
    return squared / (inside.sum(dim=(1, 2, 3)) * 2).clamp(min=1)


def masked_recon_mse(recon: Tensor, x: Tensor) -> Tensor:
    return torch.mean(masked_recon_error(recon, x))
