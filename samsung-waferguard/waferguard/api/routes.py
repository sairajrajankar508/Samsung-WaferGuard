"""HTTP endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from waferguard.agent.security import verify_token
from waferguard.agent.state import InvestigationState
from waferguard.api.deps import AppState, Case, get_case, get_state
from waferguard.api.schemas import Decision, ExcursionAccepted, ExcursionRequest
from waferguard.config import TZ
from waferguard.core.decorators import (
    LATENCIES_MS,
    audit_log_var,
    case_id_var,
    immutable_audit_log,
)

router = APIRouter()
INVESTIGATION_TIMEOUT_S = 170
STATIC = Path(__file__).parent / "static"


async def _notify(case: Case) -> None:
    async with case.changed:
        case.changed.notify_all()


async def _investigate(app: AppState, case: Case) -> None:
    try:
        async with asyncio.timeout(INVESTIGATION_TIMEOUT_S):
            async for _, state in app.services.agent.astream(case.state):
                case.state = state
                await _notify(case)
        case.status = "PENDING_APPROVAL" if case.state.dossier else "NEEDS_REVIEW"
    except TimeoutError:
        case.status, case.error = "FAILED", "investigation timed out"
    except Exception as exc:  # surfaced to the engineer, never swallowed
        case.status, case.error = "FAILED", f"{type(exc).__name__}: {exc}"
    finally:
        case.time_to_triage_s = round(time.perf_counter() - case.started, 2)
        await _notify(case)


@router.post("/v1/excursions", status_code=202, response_model=ExcursionAccepted)
async def create_excursion(body: ExcursionRequest, request: Request) -> ExcursionAccepted:
    app = get_state(request)
    wafers = app.services.vision.lot_wafers(body.lot_id)  # type: ignore[attr-defined]
    if not wafers:
        raise HTTPException(404, f"unknown lot_id {body.lot_id!r}")
    if body.wafer_ids:
        foreign = set(body.wafer_ids) - set(wafers)
        if foreign:
            raise HTTPException(422, f"wafer_ids not in lot: {sorted(foreign)[:3]}")
        wafers = body.wafer_ids
    case_id = app.new_case_id(body.detected_ts or datetime.now(ZoneInfo(TZ)))
    state = InvestigationState(case_id, body.lot_id, wafers, body.detected_at_tool)
    case = app.cases[case_id] = Case(state, started=time.perf_counter())
    task = asyncio.create_task(_investigate(app, case))
    app.tasks.add(task)
    task.add_done_callback(app.tasks.discard)
    return ExcursionAccepted(case_id=case_id, status=case.status,
                             stream_url=f"/v1/excursions/{case_id}/stream")  # fmt: skip


def _view(case: Case) -> dict[str, Any]:
    state, dossier = case.state, case.state.dossier
    out: dict[str, Any] = {
        "case_id": state.case_id, "lot_id": state.lot_id, "status": case.status,
        "wafer_ids": state.wafer_ids, "trace": state.trace, "error": case.error,
        "time_to_triage_s": case.time_to_triage_s, "decided_by": case.decided_by,
        "actions_recorded": case.actions_recorded, "requires_human_approval": True,
    }  # fmt: skip
    if state.signature:
        s = state.signature
        out["signature"] = {"class": s.label, "p": s.probability, "novelty_score": s.novelty_score,
                            "radial_edge_ratio": s.edge_ratio,
                            "gradcam_peak": list(s.gradcam_peak)}  # fmt: skip
    if dossier:
        out["root_cause"] = {"chamber_id": dossier.d4_root_cause.chamber_id,
                             "confidence": dossier.d4_root_cause.confidence}  # fmt: skip
        out["falsified"] = [f.model_dump() for f in dossier.falsified_hypotheses]
        out["citations"] = dossier.citations
        out["recommended_actions"] = [a.action for a in dossier.d3_containment]
        out["dossier"] = dossier.model_copy(update={"status": case.status}).model_dump(mode="json")
        out["audit_hash"] = state.audit_hash
    return out


@router.get("/v1/excursions/{case_id}")
async def read_excursion(case_id: str, request: Request) -> dict[str, Any]:
    return _view(get_case(request, case_id))


@router.get("/v1/excursions/{case_id}/stream")
async def stream_excursion(case_id: str, request: Request) -> EventSourceResponse:
    case = get_case(request, case_id)

    async def events() -> AsyncIterator[dict[str, str]]:
        sent = 0
        while True:
            async with case.changed:
                if sent >= len(case.state.trace) and case.status == "INVESTIGATING":
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(case.changed.wait(), 1.0)
            for entry in case.state.trace[sent:]:
                yield {"event": "step", "data": json.dumps(entry)}
                sent += 1
            if case.status != "INVESTIGATING" and sent >= len(case.state.trace):
                yield {"event": "done", "data": json.dumps({"status": case.status})}
                return

    return EventSourceResponse(events())


@immutable_audit_log("approval")
def record_decision(case_id: str, engineer_id: str, decision: str) -> str:
    return decision


def _decide(case_id: str, body: Decision, request: Request, decision: str) -> dict[str, Any]:
    app, case = get_state(request), get_case(request, case_id)
    if app.executor is None:
        raise HTTPException(503, "approvals are disabled: WG_APPROVAL_SECRET is not set")
    audit_token = audit_log_var.set(app.services.audit)
    case_token = case_id_var.set(case_id)
    try:
        if not verify_token(app.executor.secret, case_id, body.engineer_id, body.token):
            record_decision(case_id, body.engineer_id, "REFUSED_BAD_TOKEN")
            raise HTTPException(403, "invalid approval token")
        if case.status != "PENDING_APPROVAL" or case.state.dossier is None:
            raise HTTPException(409, f"case is {case.status}, not PENDING_APPROVAL")
        record_decision(case_id, body.engineer_id, decision)
        if decision == "APPROVED":
            case.actions_recorded = app.executor.execute(
                case_id, body.engineer_id, body.token, case.state.dossier.d3_containment
            )
        case.status, case.decided_by = decision, body.engineer_id
    finally:
        case_id_var.reset(case_token)
        audit_log_var.reset(audit_token)
    return _view(case)


@router.post("/v1/dossiers/{case_id}/approve")
async def approve(case_id: str, body: Decision, request: Request) -> dict[str, Any]:
    return _decide(case_id, body, request, "APPROVED")


@router.post("/v1/dossiers/{case_id}/reject")
async def reject(case_id: str, body: Decision, request: Request) -> dict[str, Any]:
    return _decide(case_id, body, request, "REJECTED")


@router.get("/v1/health")
async def health(request: Request) -> dict[str, Any]:
    services = get_state(request).services
    breakers = {
        "telemetry_store": str(type(services.store).cohort.breaker.state),  # type: ignore[attr-defined]
        "rag": str(type(services.retriever).search.breaker.state),  # type: ignore[attr-defined]
        "llm": str(services.agent._llm_call.breaker.state),  # type: ignore[attr-defined]
    }
    latency = {
        name: round(sorted(values)[int(0.95 * (len(values) - 1))], 2)
        for name, values in LATENCIES_MS.items()
        if values
    }
    degraded = any(state != "CLOSED" for state in breakers.values())
    return {"status": "DEGRADED" if degraded else "OK", "breakers": breakers,
            "p95_ms": latency, "audit_head": services.audit.head}  # fmt: skip


@router.get("/v1/wafers/{wafer_id}")
async def wafer(wafer_id: str, request: Request) -> dict[str, Any]:
    vision = get_state(request).services.vision
    try:
        maps = await asyncio.to_thread(vision.wafer_map, wafer_id)  # type: ignore[attr-defined]
        heat = await asyncio.to_thread(vision.heatmap, wafer_id)  # type: ignore[attr-defined]
    except KeyError:
        raise HTTPException(404, "unknown wafer_id") from None
    return {"die": (maps[0] + 2 * maps[1]).tolist(), "heat": heat.round(3).tolist()}


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
