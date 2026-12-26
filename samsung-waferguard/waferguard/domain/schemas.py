"""Pydantic contracts for tools and the 8D dossier."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from waferguard.config import DETECTION_MODULES

Action = Literal["HOLD_LOTS", "DRY_CLEAN", "INSPECT_FOCUS_RING", "INSPECT_SHOWERHEAD",
                 "CHECK_BAKE_PLATE", "INSPECT_CMP_HEAD", "INSPECT_HANDLER", "SEASON_CHAMBER",
                 "ENGINEER_REVIEW", "MONITOR"]  # fmt: skip
Strength = Literal["STRONG", "MODERATE", "WEAK", "NONE", "INSUFFICIENT"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Novelty(Strict):
    recon_mse: float
    mahalanobis: float
    score: float
    is_novel: bool


class VisionSignature(Strict):
    wafer_id: str = ""
    class_probs: dict[str, float]
    novelty: Novelty
    radial_profile: list[float]
    edge_ratio: float
    lineness: float
    gradcam_peak: tuple[int, int]
    severity_yield_loss_pct: float

    @property
    def top_class(self) -> str:
        return max(self.class_probs, key=self.class_probs.__getitem__)


class AnalyzeInput(Strict):
    wafer_ids: list[str] = Field(min_length=1, max_length=256)
    return_gradcam: bool = True


class AnalyzeOutput(Strict):
    results: list[VisionSignature]
    model_version: str


class CohortInput(Strict):
    chamber_id: str = Field(pattern=r"^[A-Z]+-\d{2}[A-Z]?$")
    center_ts: datetime
    window_h: float = Field(default=4, gt=0, le=24)
    signature: str
    exclude_lot: str = ""


class CohortStats(Strict):
    chamber_id: str
    module: str
    cohort_lots: int
    cohort_wafers: int
    signature_match_rate: float
    baseline_match_rate: float
    lift: float
    yield_delta_pts: float
    sensor_drift: dict[str, float]
    drift_z: float
    hours_since_wet_clean: float | None
    hours_since_any_clean: float | None
    missing_fraction: float
    skew_corrected_s: float
    evidence_strength: Strength


class SopHit(Strict):
    doc_id: str
    score: float
    text: str
    module: str
    signatures: list[str]
    sensors: list[str]


class RagInput(Strict):
    query: str = Field(min_length=3, max_length=500)
    module: str | None = None
    k: int = Field(default=4, ge=1, le=20)


class RootCause(Strict):
    chamber_id: str
    module: str
    confidence: float = Field(ge=0, le=1)
    evidence: str


class FalsifiedHypothesis(Strict):
    chamber_id: str
    module: str
    evidence: str = Field(pattern=r"\d")  # must quote at least one number


class ContainmentAction(Strict):
    action: Action
    target: str
    rationale: str


class EightDDossier(Strict):
    case_id: str = Field(pattern=r"^EXC-\d{4}-\d{4}-\d{4}$")
    d2_problem: str = Field(min_length=40)
    d3_containment: list[ContainmentAction] = Field(min_length=1)
    d4_root_cause: RootCause
    falsified_hypotheses: list[FalsifiedHypothesis] = Field(min_length=1)
    d5_corrective: list[str]
    citations: list[str] = Field(min_length=1)
    ranked_chambers: list[str]
    mode: Literal["RULE", "LLM", "DEGRADED"] = "RULE"
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_APPROVAL"

    @field_validator("d4_root_cause")
    @classmethod
    def not_downstream(cls, v: RootCause) -> RootCause:
        if v.module in DETECTION_MODULES or v.chamber_id.split("-")[0] in DETECTION_MODULES:
            raise ValueError("detection tool cannot be named as root cause")
        return v
