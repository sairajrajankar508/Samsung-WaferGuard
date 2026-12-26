"""Application state: cases held in memory, plus the shared services."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from fastapi import HTTPException, Request

from waferguard.agent.security import ActionExecutor
from waferguard.agent.service import Services
from waferguard.agent.state import InvestigationState


@dataclass(slots=True)
class Case:
    state: InvestigationState
    status: str = "INVESTIGATING"
    error: str = ""
    started: float = 0.0
    time_to_triage_s: float | None = None
    decided_by: str = ""
    actions_recorded: list[str] = field(default_factory=list)
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)


@dataclass(slots=True)
class AppState:
    services: Services
    executor: ActionExecutor | None
    cases: dict[str, Case] = field(default_factory=dict)
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    sequence: int = 0

    def new_case_id(self, detected: datetime) -> str:
        self.sequence += 1
        return f"EXC-{detected:%Y-%m%d}-{self.sequence:04d}"


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.wg
    return state


def get_case(request: Request, case_id: str) -> Case:
    case = get_state(request).cases.get(case_id)
    if case is None:
        raise HTTPException(404, "unknown case_id")
    return case
