"""WaferNet-Hybrid: shared encoder with classifier, decoder and severity-fusion heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from waferguard.config import KNOWN_CLASSES, SENSOR_DIM
from waferguard.models.blocks import ResidualBlock, SpatialAttention


@dataclass(slots=True)
class NetOutput:
    logits: Tensor  # [B, 7]
    recon: Tensor  # [B, 2, 64, 64] in [0, 1]
    severity: Tensor  # [B] predicted yield loss, fraction
    z: Tensor  # [B, 256]
    features: Tensor  # [B, 256, 8, 8] last residual block, used by Grad-CAM


def prepare_input(batch: Tensor) -> Tensor:
    """uint8 ``[B, 3, 64, 64]`` -> float; the radial channel is rescaled to [0, 1]."""
    out = batch.float()
    out[:, 2] = out[:, 2] / 255.0
    return out


class WaferNetHybrid(nn.Module):
    def __init__(
        self, attention: bool = True, sensor_dim: int = SENSOR_DIM, width: int = 32
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()
        )
        self.block1 = ResidualBlock(width, width * 2)
        self.block2 = ResidualBlock(width * 2, width * 4)
        self.attention: nn.Module = SpatialAttention() if attention else nn.Identity()
        self.block3 = ResidualBlock(width * 4, width * 8)
        self.embed_dim = width * 8
        self.classifier = nn.Linear(self.embed_dim, len(KNOWN_CLASSES))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(width * 8, width * 4, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 4, width * 2, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 2, 2, 4, 2, 1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.embed_dim + sensor_dim, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.sensor_dim = sensor_dim

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self.block3(self.attention(self.block2(self.block1(self.stem(x)))))
        return features, features.mean(dim=(2, 3))

    def forward(self, x: Tensor, sensors: Tensor | None = None) -> NetOutput:
        features, z = self.encode(x)
        if sensors is None:
            sensors = z.new_zeros((z.shape[0], self.sensor_dim))
        severity = torch.sigmoid(self.fusion(torch.cat([z, sensors], dim=1))).squeeze(1)
        return NetOutput(
            logits=self.classifier(z),
            recon=torch.sigmoid(self.decoder(features)),
            severity=severity,
            z=z,
            features=features,
        )
