"""Slotted immutable descriptors."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True, frozen=True)
class RouteStep:
    step_seq: int
    step_name: str
    module: str
    chamber_id: str
    track_in_ts: datetime
    track_out_ts: datetime

    @property
    def mid_ts(self) -> datetime:
        return self.track_in_ts + (self.track_out_ts - self.track_in_ts) / 2


@dataclass(slots=True, frozen=True)
class WaferLotDescriptor:
    lot_id: str
    product: str
    wafer_rows: tuple[int, ...]
    route: tuple[RouteStep, ...]
    test_ts: datetime
