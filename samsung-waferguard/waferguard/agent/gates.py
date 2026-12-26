"""Hard rules. They are plain code: neither an LLM nor a technician note can change them."""

from __future__ import annotations

from dataclasses import dataclass

from waferguard.agent.security import ActionExecutor
from waferguard.config import DETECTION_MODULES
from waferguard.domain.schemas import CohortStats
from waferguard.rag.retriever import HybridRetriever

REFUTE_LIFT = 1.2
HOLD_YIELD_DELTA_PTS = -2.0
HOLD_DRIFT_Z = 3.0


class GateError(RuntimeError):
    pass


def is_refuted(stats: CohortStats) -> bool:
    """Refuted only on a numeric result: no enrichment, or no sensor drift at all."""
    if stats.evidence_strength == "INSUFFICIENT":
        return False
    return stats.lift <= REFUTE_LIFT or stats.drift_z < HOLD_DRIFT_Z


def supports_hold(stats: CohortStats) -> bool:
    """Two-evidence rule: cohort yield loss AND sensor drift."""
    return stats.yield_delta_pts <= HOLD_YIELD_DELTA_PTS and stats.drift_z >= HOLD_DRIFT_Z


@dataclass(slots=True, frozen=True)
class FalsificationGate:
    def check(self, root: str, evidence: dict[str, CohortStats]) -> list[str]:
        refuted = [c for c, s in evidence.items() if c != root and is_refuted(s)]
        if not refuted:
            raise GateError("no competing hypothesis has been refuted with numeric evidence")
        return refuted


@dataclass(slots=True, frozen=True)
class DownstreamBlameGate:
    def allows(self, chamber_id: str, module: str) -> bool:
        return module not in DETECTION_MODULES and chamber_id.split("-")[0] not in DETECTION_MODULES


@dataclass(slots=True, frozen=True)
class ApprovalGate:
    executor: ActionExecutor


@dataclass(slots=True, frozen=True)
class CitationValidator:
    """A cited ID must exist and its text must mention the signature or a related sensor."""

    retriever: HybridRetriever

    def valid(self, doc_id: str, signature: str, sensors: list[str]) -> bool:
        for chunk in self.retriever.lookup(doc_id):
            if signature in chunk.signatures or signature in chunk.text:
                return True
            if any(sensor in chunk.text for sensor in sensors):
                return True
        return False

    def filter(self, doc_ids: list[str], signature: str, sensors: list[str]) -> list[str]:
        unique = dict.fromkeys(doc_ids)
        return [d for d in unique if self.valid(d, signature, sensors)]
