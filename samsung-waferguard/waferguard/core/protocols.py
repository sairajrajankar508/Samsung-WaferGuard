"""Structural interfaces between the layers."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    import torch

    from waferguard.domain.schemas import CohortStats, SopHit, VisionSignature


class FeatureExtractor(Protocol):
    name: str

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame: ...


class TelemetryStore(Protocol):
    async def cohort(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta,
        signature: str,
        exclude_lot: str,
    ) -> CohortStats: ...


class VisionModel(Protocol):
    def analyze(self, batch: torch.Tensor) -> list[VisionSignature]: ...


class Retriever(Protocol):
    def search(self, query: str, module: str | None, k: int) -> list[SopHit]: ...
