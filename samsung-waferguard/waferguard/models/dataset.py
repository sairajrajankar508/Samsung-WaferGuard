"""Memmap-backed dataset, batch generator and batched augmentations."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from waferguard.config import KNOWN_CLASSES, SENSOR_DIM

LABEL_INDEX = {name: i for i, name in enumerate(KNOWN_CLASSES)}


class MemmapWaferDataset(Dataset[tuple[Tensor, int, int]]):
    """One row per item is read from disk, so RAM does not grow with N."""

    def __init__(self, memmap_path: Path, index: pd.DataFrame) -> None:
        self.memmap_path = memmap_path
        self.rows = index["row"].to_numpy(np.int64)
        labels = index["failure_type"].astype(str).map(LABEL_INDEX).fillna(-1)
        self.labels = labels.to_numpy(np.int64)
        self._maps: npt.NDArray[np.uint8] | None = None

    @property
    def maps(self) -> npt.NDArray[np.uint8]:
        if self._maps is None:
            self._maps = np.load(self.memmap_path, mmap_mode="r")
        return self._maps

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int) -> tuple[Tensor, int, int]:
        row = int(self.rows[item])
        return torch.from_numpy(np.array(self.maps[row])), int(self.labels[item]), row

    def batch(self, items: npt.NDArray[np.int64]) -> tuple[Tensor, Tensor]:
        """Fast path: one fancy-indexed read for a whole batch."""
        maps = np.array(self.maps[self.rows[items]])
        return torch.from_numpy(maps), torch.from_numpy(self.labels[items])


def iter_wafer_batches(
    memmap_path: Path, index: pd.DataFrame, batch_size: int = 256
) -> Iterator[tuple[Tensor, list[str], list[str]]]:
    """Generator for scoring jobs: ``(uint8 tensor [B,3,64,64], labels, wafer_ids)``."""
    maps = np.load(memmap_path, mmap_mode="r")
    rows = index["row"].to_numpy(np.int64)
    labels = index["failure_type"].astype(str).to_numpy()
    ids = index["wafer_id"].to_numpy()
    for start in range(0, len(index), batch_size):
        stop = start + batch_size
        batch = torch.from_numpy(np.array(maps[rows[start:stop]]))
        yield batch, labels[start:stop].tolist(), ids[start:stop].tolist()


def sensor_matrix(summary: pd.DataFrame, columns: list[str]) -> npt.NDArray[np.float32]:
    """Robust z-scores scaled for the fusion head; 0 means 'nominal or not applicable'."""
    values = summary.reindex(columns=columns).to_numpy(np.float32)
    if values.shape[1] != SENSOR_DIM:
        raise ValueError(f"expected {SENSOR_DIM} sensor columns, got {values.shape[1]}")
    out: npt.NDArray[np.float32] = np.clip(np.nan_to_num(values), -15, 15) / 5.0
    return out


def augment(batch: Tensor, generator: torch.Generator, max_deg: float = 15.0,
            drop_pass: float = 0.02) -> Tensor:  # fmt: skip
    """Random k*90 rotation, flips, small rotation (nearest) and passing-die dropout."""
    b = batch.shape[0]

    def device_rand(*shape: int) -> Tensor:
        return torch.rand(shape, generator=generator)

    turns = torch.randint(0, 4, (b,), generator=generator).float() * math.pi / 2
    small = (device_rand(b) * 2 - 1) * math.radians(max_deg)
    angle = turns + small
    flip = torch.where(device_rand(b) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(angle) * flip, -torch.sin(angle)
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(angle) * flip, torch.cos(angle)
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    out = F.grid_sample(batch, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if drop_pass > 0:
        keep = device_rand(b, out.shape[2], out.shape[3]) >= drop_pass
        out[:, 0] = out[:, 0] * keep
    return out
