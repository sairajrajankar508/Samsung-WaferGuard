"""LangGraph state machine: OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE (<= 4) -> DRAFT."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from waferguard.agent.gates import (
    CitationValidator,
    DownstreamBlameGate,
    FalsificationGate,
    GateError,
    is_refuted,
    supports_hold,
)
from waferguard.agent.providers.factory import LLMProvider, Message
from waferguard.agent.security import quote_note
from waferguard.agent.state import InvestigationState, SignatureSummary, Suspect
from waferguard.agent.tools import DraftInput, ToolBox
from waferguard.config import DETECTION_MODULES, TZ
from waferguard.core.audit import HashChainAuditLog
from waferguard.core.decorators import audit_log_var, case_id_var, circuit_breaker
from waferguard.data.sop_corpus import FAULTS
from waferguard.domain.schemas import (
    Action,
    AnalyzeInput,
    CohortInput,
    CohortStats,
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    RagInput,
    RootCause,
    VisionSignature,
)
from waferguard.rag.retriever import HybridRetriever

PRIMARY_PRIOR = 1.0
OTHER_PRIOR = 0.25
PROMPT = Path(__file__).parent / "prompts" / "system_v1.md"


class FabStore(Protocol):
    """What the agent needs beyond cohort statistics."""

    pm: pd.DataFrame

    def route(self, lot_id: str) -> pd.DataFrame: ...


class LLMVerdict(BaseModel):
    root_chamber_id: str
    problem_statement: str


class GraphState(TypedDict):
    inv: InvestigationState


def modules_for(signature: str) -> tuple[str, ...]:
    return tuple(FAULTS[signature][0].split("/")) if signature in FAULTS else ()


def summarise_signature(vision: list[VisionSignature]) -> SignatureSummary:
    """Lot-level call from per-wafer results. Unclear evidence becomes NOVEL, never forced."""
    defective = [v for v in vision if v.novelty.is_novel or v.top_class != "none"]
    if len(defective) < 2:
        label, members, probability = "none", vision, 1.0
    else:
        novel = [v for v in defective if v.novelty.is_novel]
        if len(novel) > len(defective) / 2:
            label, members, probability = "NOVEL", novel, 0.0
        else:
            known = [v for v in defective if not v.novelty.is_novel and v.top_class != "none"]
            label = Counter(v.top_class for v in known).most_common(1)[0][0]
            members = [v for v in known if v.top_class == label]
            probability = sum(v.class_probs[label] for v in members) / len(members)
            if probability < 0.5:
                label = "NOVEL"
    n = len(members)
    strongest = max(members, key=lambda v: v.severity_yield_loss_pct)
    return SignatureSummary(
        label=label,
        probability=round(probability, 3),
        novelty_score=round(sum(v.novelty.score for v in members) / n, 3),
        edge_ratio=round(sum(v.edge_ratio for v in members) / n, 3),
        lineness=round(sum(v.lineness for v in members) / n, 3),
        gradcam_peak=strongest.gradcam_peak,
        n_wafers=len(vision),
        n_defective=len(defective),
    )


def likelihood(stats: CohortStats) -> float:
    if stats.evidence_strength == "INSUFFICIENT":
        return 0.3
    value = math.exp(min(stats.drift_z, 12.0) / 3.0) * max(stats.lift, 0.1)
    return value * (0.2 if is_refuted(stats) else 1.0)


def numbers_in(text: str) -> set[str]:
    return {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", text)}


def evidence_line(stats: CohortStats) -> str:
    return (
        f"cohort of {stats.cohort_lots} lots: signature match {stats.lift:.2f}x baseline, "
        f"drift z={stats.drift_z:.1f}, yield delta {stats.yield_delta_pts:.1f} pts "
        f"({stats.evidence_strength})"
    )


class InvestigationAgent:
    def __init__(
        self,
        toolbox: ToolBox,
        fab: FabStore,
        retriever: HybridRetriever,
        audit: HashChainAuditLog,
        provider: LLMProvider,
        max_loops: int = 4,
    ) -> None:
        self.tools = toolbox
        self.fab = fab
        self.retriever = retriever
        self.audit = audit
        self.provider = provider
        self.max_loops = max_loops
        self.falsification = FalsificationGate()
        self.downstream = DownstreamBlameGate()
        self.citations = CitationValidator(retriever)
        self._llm_call = circuit_breaker(failure_threshold=3, recovery_s=30)(provider.complete)
        self.graph = self._build()

    def _build(self) -> Any:
        graph: StateGraph[GraphState] = StateGraph(GraphState)
        graph.add_node("observe", self.observe)  # type: ignore[call-overload]
        graph.add_node("hypothesise", self.hypothesise)  # type: ignore[call-overload]
        graph.add_node("verify", self.verify)  # type: ignore[call-overload]
        graph.add_node("reevaluate", self.reevaluate)  # type: ignore[call-overload]
        graph.add_node("retrieve", self.retrieve)  # type: ignore[call-overload]
        graph.add_node("draft", self.draft)  # type: ignore[call-overload]
        graph.add_edge(START, "observe")
        graph.add_edge("observe", "hypothesise")
        graph.add_edge("hypothesise", "verify")
        graph.add_edge("verify", "reevaluate")
        graph.add_conditional_edges("reevaluate", self.next_step, ["hypothesise", "retrieve"])
        graph.add_edge("retrieve", "draft")
        graph.add_edge("draft", END)
        return graph.compile()

    async def astream(self, state: InvestigationState) -> Any:
        """Yield the state after each node, with the audit log bound for this case."""
        audit_token = audit_log_var.set(self.audit)
        case_token = case_id_var.set(state.case_id)
        try:
            async for update in self.graph.astream({"inv": state}, stream_mode="updates"):
                for node, payload in update.items():
                    yield node, payload["inv"]
        finally:
            case_id_var.reset(case_token)
            audit_log_var.reset(audit_token)

    async def run(self, state: InvestigationState) -> InvestigationState:
        async for _, updated in self.astream(state):
            state = updated
        return state

    # nodes -----------------------------------------------------------------

    async def observe(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        request = AnalyzeInput(wafer_ids=state.wafer_ids)
        output = await asyncio.to_thread(self.tools.analyze_wafer_vision_signature, request)
        state.vision = output.results
        state.signature = summarise_signature(output.results)
        s = state.signature
        state.log(
            "OBSERVE",
            f"{s.n_defective}/{s.n_wafers} wafers defective; signature {s.label} "
            f"(p={s.probability}, novelty={s.novelty_score})",
        )
        return {"inv": state}

    def _candidates(self, state: InvestigationState) -> list[Suspect]:
        route = self.fab.route(state.lot_id)
        detection = route[route["module"].isin(DETECTION_MODULES)]
        if state.detected_at_tool:
            named = route[route["chamber_id"] == state.detected_at_tool]
            detection = named if len(named) else detection
        first = int(detection["step_seq"].min()) if len(detection) else len(route) + 1
        upstream = route[route["step_seq"] < first]
        assert state.signature is not None
        preferred = modules_for(state.signature.label)
        out = []
        for row in upstream.to_dict("records"):
            if not self.downstream.allows(row["chamber_id"], row["module"]):
                continue
            prior = PRIMARY_PRIOR if row["module"] in preferred else OTHER_PRIOR
            out.append(
                Suspect(
                    row["chamber_id"],
                    row["module"],
                    row["step_name"],
                    row["mid_ts"].to_pydatetime(),
                    prior,
                )  # fmt: skip
            )
        return sorted(out, key=lambda s: (-s.prior, s.ts))

    async def hypothesise(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        if state.loops == 0:
            candidates = self._candidates(state)
            if len(candidates) < 2:
                raise GateError("fewer than two upstream candidates on this route")
            state.candidates = candidates
            primary = [s for s in candidates if s.prior == PRIMARY_PRIOR]
            others = [s for s in candidates if s.prior != PRIMARY_PRIOR]
            # competing modules are tested in the first round so falsification is possible
            first = primary + others[: max(2, 4 - len(primary))]
            state.pending = [s for s in candidates if s not in first]
            batch = first
            detector = state.detected_at_tool or "inspection/test tools"
            state.log("HYPOTHESISE", f"{detector} excluded: detection is not cause")
        else:
            batch, state.pending = state.pending[:4], state.pending[4:]
        state.suspects |= {f"{s.chamber_id}@{s.step_name}": s for s in batch}
        state.log("HYPOTHESISE", "testing " + ", ".join(f"{s.chamber_id}({s.step_name})"
                                                        for s in batch))  # fmt: skip
        state.candidates = batch
        return {"inv": state}

    async def verify(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        assert state.signature is not None
        label = state.signature.label
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(
                    self.tools.query_upstream_chamber_cohort(
                        CohortInput(
                            chamber_id=s.chamber_id,
                            center_ts=s.ts,
                            window_h=4,
                            signature=label,
                            exclude_lot=state.lot_id,
                        )  # fmt: skip
                    )
                )
                for s in state.candidates
            ]
        for suspect, task in zip(state.candidates, tasks, strict=True):
            stats = task.result()
            old = state.evidence.get(suspect.chamber_id)
            # a chamber can appear twice on a route; keep its most incriminating visit
            if old is None or likelihood(stats) > likelihood(old):
                state.evidence[suspect.chamber_id] = stats
                state.suspects[suspect.chamber_id] = suspect
        return {"inv": state}

    async def reevaluate(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        weighted = {
            chamber: state.suspects[chamber].prior * likelihood(stats)
            for chamber, stats in state.evidence.items()
        }
        total = sum(weighted.values()) or 1.0
        state.scores = {chamber: round(value / total, 4) for chamber, value in weighted.items()}
        state.loops += 1
        best = state.ranked()[0]
        state.log(
            "RE-EVALUATE",
            f"loop {state.loops}: leading {best} ({state.scores[best]:.2f}) - "
            + evidence_line(state.evidence[best]),
        )
        return {"inv": state}

    def next_step(self, graph_state: GraphState) -> str:
        state = graph_state["inv"]
        best = state.evidence[state.ranked()[0]]
        convincing = best.evidence_strength in {"STRONG", "MODERATE"}
        refuted = any(is_refuted(s) for c, s in state.evidence.items() if c != best.chamber_id)
        if state.pending and state.loops < self.max_loops and not (convincing and refuted):
            return "hypothesise"
        return "retrieve"

    async def retrieve(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        assert state.signature is not None
        label = state.signature.label
        best = state.evidence[state.ranked()[0]]
        if label in FAULTS:
            _, sensors, _, cause, symptom = FAULTS[label]
            query = f"{label} {symptom} {cause} {' '.join(sensors)}"
            module: str | None = best.module
        else:
            query, module = "unrecognised novel wafer signature procedure", "GEN"
        request = RagInput(query=query, module=module, k=6)
        output = await asyncio.to_thread(self.tools.retrieve_fab_sop_and_8d_rag, request)
        state.hits = output.hits
        state.log("RETRIEVE", ", ".join(h.doc_id for h in state.hits))
        return {"inv": state}

    def _notes(self, chamber_id: str, state: InvestigationState) -> list[str]:
        anchor = pd.Timestamp(state.suspects[chamber_id].ts).tz_convert(TZ)
        pm = self.fab.pm
        near = pm[
            (pm["chamber_id"] == chamber_id)
            & (pm["end_ts"] >= anchor - timedelta(days=3))
            & (pm["end_ts"] <= anchor)
        ]
        return [quote_note(str(note)) for note in near["technician_note"].tail(3)]

    async def _ask_llm(self, state: InvestigationState, supported: list[str]) -> LLMVerdict | None:
        """Returns None for the rule provider, on any failure, or for an unsupported answer."""
        if self.provider.name == "rule":
            return None
        payload = {
            "signature": state.signature.label if state.signature else "",
            "supported_chambers": supported,
            "evidence": {c: s.model_dump(mode="json") for c, s in state.evidence.items()},
            "notes": {c: self._notes(c, state) for c in supported},
        }
        messages = [
            Message("system", PROMPT.read_text(encoding="utf-8")),
            Message("user", json.dumps(payload)),
        ]
        try:
            result = await asyncio.wait_for(self._llm_call(messages, [], LLMVerdict), 60)
            verdict = result.parsed
            if not isinstance(verdict, LLMVerdict) or verdict.root_chamber_id not in supported:
                raise ValueError("reply did not name a supported chamber")
        except Exception as exc:  # any provider failure falls back to rules
            state.mode = "DEGRADED"
            state.log("DEGRADED", f"LLM unavailable or invalid ({type(exc).__name__}); rules used")
            return None
        state.mode = "LLM"
        unknown = numbers_in(verdict.problem_statement) - numbers_in(json.dumps(payload))
        if unknown:
            verdict = verdict.model_copy(update={"problem_statement": ""})
        return verdict

    def _actions(self, state: InvestigationState, root: CohortStats) -> list[ContainmentAction]:
        assert state.signature is not None
        label = state.signature.label
        convincing = root.evidence_strength in {"STRONG", "MODERATE"}
        if label == "NOVEL":
            return [ContainmentAction(action="ENGINEER_REVIEW", target=state.lot_id,
                                      rationale="pattern matches no known signature")]  # fmt: skip
        if not (convincing and supports_hold(root)):
            recheck = state.suspects[root.chamber_id].ts + timedelta(hours=8)
            return [ContainmentAction(
                action="MONITOR", target=root.chamber_id,
                rationale="not enough evidence yet for a hold; "
                f"re-check after {recheck:%m-%d %H:%M}",
            )]  # fmt: skip
        rationale = evidence_line(root)
        actions: list[Action] = ["HOLD_LOTS"]
        actions += [a for a in FAULTS[label][2]]  # type: ignore[misc]
        return [
            ContainmentAction(action=a, target=root.chamber_id, rationale=rationale)
            for a in actions
        ]

    async def draft(self, graph_state: GraphState) -> GraphState:
        state = graph_state["inv"]
        assert state.signature is not None
        label = state.signature.label
        ranked = state.ranked()
        supported = [
            c for c in ranked if state.evidence[c].evidence_strength in {"STRONG", "MODERATE"}
        ] or ranked[:1]
        verdict = await self._ask_llm(state, supported[:3])
        root_id = verdict.root_chamber_id if verdict else ranked[0]
        ranked = [root_id] + [c for c in ranked if c != root_id]
        root = state.evidence[root_id]

        try:
            refuted = self.falsification.check(root_id, state.evidence)
        except GateError as exc:
            state.log("BLOCKED", str(exc))
            return {"inv": state}
        sensors = list(FAULTS[label][1]) if label in FAULTS else []
        cited = self.citations.filter([h.doc_id for h in state.hits], label, sensors)
        if not cited:
            state.log("BLOCKED", "no retrieved document supports the claim")
            return {"inv": state}

        s = state.signature
        problem = (
            f"Lot {state.lot_id}: {s.n_defective} of {s.n_wafers} wafers show signature {label} "
            f"(p={s.probability}, edge ratio {s.edge_ratio}). Leading upstream suspect "
            f"{root_id}: {evidence_line(root)}."
        )
        if root.evidence_strength not in {"STRONG", "MODERATE"}:
            problem += " Evidence is not yet sufficient to confirm this cause."
        if verdict and verdict.problem_statement:
            problem = verdict.problem_statement if len(verdict.problem_statement) >= 40 else problem
        cause = FAULTS[label][3] if label in FAULTS else "unknown (novel pattern)"
        dossier = EightDDossier(
            case_id=state.case_id,
            d2_problem=problem,
            d3_containment=self._actions(state, root),
            d4_root_cause=RootCause(
                chamber_id=root_id,
                module=root.module,
                confidence=min(state.scores[root_id], 1.0),
                evidence=f"{cause}; {evidence_line(root)}",
            ),  # fmt: skip
            falsified_hypotheses=[
                FalsifiedHypothesis(
                    chamber_id=c,
                    module=state.evidence[c].module,
                    evidence=evidence_line(state.evidence[c]),
                )  # fmt: skip
                for c in sorted(refuted, key=lambda c: state.scores[c], reverse=True)[:5]
            ],
            d5_corrective=[
                f"Verify {', '.join(sensors) or 'sensor traces'} on {root_id} "
                "before releasing the chamber",
                "Re-run a monitor wafer and compare the failure map",
            ],  # fmt: skip
            citations=cited[:4],
            ranked_chambers=ranked,
            mode=state.mode,
        )
        request = DraftInput(dossier=dossier, hypotheses_tested=len(state.evidence))
        state.dossier = self.tools.draft_8d_containment_dossier(request)
        state.audit_hash = self.audit.head
        state.log("DRAFT", f"8D drafted, root {root_id}, status PENDING_APPROVAL")
        return {"inv": state}
