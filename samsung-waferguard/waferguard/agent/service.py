"""Wires settings into a ready-to-run agent."""

from __future__ import annotations

from dataclasses import dataclass

from waferguard.agent.graph import InvestigationAgent
from waferguard.agent.providers.factory import ProviderFactory
from waferguard.agent.tools import ToolBox, VisionBackend
from waferguard.config import Settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.rag.index import Embedder, build_index
from waferguard.rag.retriever import HybridRetriever


@dataclass(slots=True)
class Services:
    agent: InvestigationAgent
    vision: VisionBackend
    store: ParquetTelemetryStore
    retriever: HybridRetriever
    audit: HashChainAuditLog


def build_services(
    settings: Settings,
    vision: VisionBackend | None = None,
    embed: Embedder | None = None,
    audit_name: str = "audit.jsonl",
) -> Services:
    if vision is None:
        from waferguard.models.inference import VisionService

        vision = VisionService(settings)
    store = ParquetTelemetryStore(settings)
    retriever = HybridRetriever(build_index(settings, embed))
    audit = HashChainAuditLog(settings.artifacts_dir / "audit" / audit_name)
    agent = InvestigationAgent(
        ToolBox(vision, store, retriever), store, retriever, audit,
        ProviderFactory.create(settings), settings.max_loops,
    )  # fmt: skip
    return Services(agent, vision, store, retriever, audit)
