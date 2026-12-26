"""The four agent tools. Inputs and outputs are Pydantic models; every call is audit-logged."""

from __future__ import annotations

from datetime import timedelta
from typing import Protocol

from pydantic import Field

from waferguard.core.decorators import immutable_audit_log, timed
from waferguard.core.protocols import Retriever, TelemetryStore
from waferguard.domain.schemas import (
    AnalyzeInput,
    AnalyzeOutput,
    CohortInput,
    CohortStats,
    EightDDossier,
    RagInput,
    SopHit,
    Strict,
)


class VisionBackend(Protocol):
    def analyze_ids(self, wafer_ids: list[str], return_gradcam: bool) -> AnalyzeOutput: ...


class RagOutput(Strict):
    hits: list[SopHit]


class DraftInput(Strict):
    dossier: EightDDossier
    hypotheses_tested: int = Field(ge=2)


class ToolBox:
    def __init__(self, vision: VisionBackend, store: TelemetryStore, retriever: Retriever) -> None:
        self.vision = vision
        self.store = store
        self.retriever = retriever

    @immutable_audit_log("tool_call")
    def analyze_wafer_vision_signature(self, request: AnalyzeInput) -> AnalyzeOutput:
        return self.vision.analyze_ids(request.wafer_ids, request.return_gradcam)

    @immutable_audit_log("tool_call")
    @timed(400)
    async def query_upstream_chamber_cohort(self, request: CohortInput) -> CohortStats:
        return await self.store.cohort(
            request.chamber_id,
            request.center_ts,
            timedelta(hours=request.window_h),
            request.signature,
            request.exclude_lot,
        )

    @immutable_audit_log("tool_call")
    def retrieve_fab_sop_and_8d_rag(self, request: RagInput) -> RagOutput:
        return RagOutput(hits=self.retriever.search(request.query, request.module, request.k))

    @immutable_audit_log("tool_call")
    def draft_8d_containment_dossier(self, request: DraftInput) -> EightDDossier:
        # construction already validated the schema, including the downstream-blame rule
        return request.dossier
