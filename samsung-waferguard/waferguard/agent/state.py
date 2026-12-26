"""Mutable state that flows through the investigation graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from waferguard.domain.schemas import CohortStats, EightDDossier, SopHit, VisionSignature


@dataclass(slots=True, frozen=True)
class Suspect:
    chamber_id: str
    module: str
    step_name: str
    ts: datetime
    prior: float


@dataclass(slots=True)
class SignatureSummary:
    label: str
    probability: float
    novelty_score: float
    edge_ratio: float
    lineness: float
    gradcam_peak: tuple[int, int]
    n_wafers: int
    n_defective: int


@dataclass(slots=True)
class InvestigationState:
    case_id: str
    lot_id: str
    wafer_ids: list[str]
    detected_at_tool: str = ""
    vision: list[VisionSignature] = field(default_factory=list)
    signature: SignatureSummary | None = None
    candidates: list[Suspect] = field(default_factory=list)
    pending: list[Suspect] = field(default_factory=list)
    evidence: dict[str, CohortStats] = field(default_factory=dict)
    suspects: dict[str, Suspect] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    hits: list[SopHit] = field(default_factory=list)
    loops: int = 0
    mode: Literal["RULE", "LLM", "DEGRADED"] = "RULE"
    dossier: EightDDossier | None = None
    trace: list[dict[str, str]] = field(default_factory=list)
    audit_hash: str = ""

    def log(self, step: str, detail: str) -> None:
        self.trace.append({"step": step, "detail": detail})

    def ranked(self) -> list[str]:
        return sorted(self.scores, key=lambda c: (-self.scores[c], c))
