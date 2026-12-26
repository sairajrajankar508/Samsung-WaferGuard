"""Request and response bodies."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ExcursionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lot_id: str = Field(min_length=1, max_length=40)
    wafer_ids: list[str] = Field(default_factory=list, max_length=100)
    detected_at_tool: str = Field(default="INSP-11", max_length=20)
    detected_ts: datetime | None = None


class ExcursionAccepted(BaseModel):
    case_id: str
    status: str
    stream_url: str


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engineer_id: str = Field(min_length=2, max_length=40, pattern=r"^[A-Za-z0-9_.\-]+$")
    token: str = Field(min_length=16, max_length=128)
