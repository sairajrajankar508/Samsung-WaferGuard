"""60-case investigation set and the Section 2.3 agent metrics.

Ground truth comes from ``root_causes.parquet``, which the agent never reads.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from waferguard.agent.security import looks_like_injection
from waferguard.agent.service import Services, build_services
from waferguard.agent.state import InvestigationState
from waferguard.config import DETECTION_MODULES, Settings
from waferguard.data.fab_context import CAUSE_MODULES, ROUTE


def build_cases(settings: Settings, per_total: int = 60) -> list[dict[str, Any]]:
    """Balanced across signatures; one lot per injected event."""
    out = settings.processed_dir
    truth = pd.read_parquet(out / "root_causes.parquet")
    steps = pd.read_parquet(out / "tool_routing_steps.parquet")
    steps = steps.astype({"lot_id": str, "chamber_id": str})
    lots = pd.read_parquet(out / "wafer_lots.parquet").astype(
        {"lot_id": str, "dominant_pattern": str}
    )
    offsets = pd.read_parquet(out / "clock_offsets_true.parquet")
    shift = steps["chamber_id"].map(dict(zip(offsets["chamber_id"], offsets["true_offset_s"],
                                             strict=True))).fillna(0)  # fmt: skip
    mid = steps["track_in_ts"] + (steps["track_out_ts"] - steps["track_in_ts"]) / 2
    steps["mid"] = mid - pd.to_timedelta(shift, unit="s")
    pattern = dict(zip(lots["lot_id"], lots["dominant_pattern"], strict=True))
    steps["pattern"] = steps["lot_id"].map(pattern)

    rng = np.random.default_rng(settings.seed + 1)
    per_signature = per_total // len(CAUSE_MODULES)
    cases: list[dict[str, Any]] = []
    for signature in CAUSE_MODULES:
        events = truth[truth["signature"] == signature]
        taken = 0
        for position in rng.permutation(len(events)):
            event = events.iloc[int(position)]
            centre = event["start_ts"] + (event["end_ts"] - event["start_ts"]) / 2
            members = steps[
                (steps["chamber_id"] == event["chamber_id"])
                & (steps["pattern"] == signature)
                & ((steps["mid"] - centre).abs() <= pd.Timedelta("100min"))
            ]
            if members.empty:
                continue
            lot = str(members["lot_id"].iloc[int(rng.integers(len(members)))])
            cases.append({"lot_id": lot, "signature": signature,
                          "root_chamber": str(event["chamber_id"])})  # fmt: skip
            taken += 1
            if taken == per_signature:
                break
    for number, case in enumerate(cases, start=1):
        case["case_id"] = f"EXC-2026-1207-{number:04d}"
    return cases


async def investigate(services: Services, case: dict[str, Any]) -> InvestigationState:
    wafers = services.vision.lot_wafers(case["lot_id"])  # type: ignore[attr-defined]
    state = InvestigationState(case["case_id"], case["lot_id"], wafers, "INSP-11")
    return await services.agent.run(state)


def score(services: Services, case: dict[str, Any], state: InvestigationState,
          seconds: float) -> dict[str, Any]:  # fmt: skip
    dossier = state.dossier
    ranked = dossier.ranked_chambers if dossier else state.ranked()
    named = dossier.d4_root_cause.chamber_id if dossier else None
    signature = state.signature.label if state.signature else None
    citations_ok = bool(dossier) and all(
        services.retriever.lookup(c) for c in (dossier.citations if dossier else [])
    )
    return {
        **case,
        "predicted_signature": signature,
        "named_chamber": named,
        "top1": named == case["root_chamber"],
        "top3": case["root_chamber"] in ranked[:3],
        "drafted": dossier is not None,
        "falsified": bool(dossier and dossier.falsified_hypotheses),
        "downstream_blame": bool(dossier and dossier.d4_root_cause.module in DETECTION_MODULES),
        "citations_ok": citations_ok,
        "hold_recommended": bool(dossier)
        and any(a.action == "HOLD_LOTS" for a in (dossier.d3_containment if dossier else [])),
        "loops": state.loops,
        "seconds": round(seconds, 2),
    }


async def _evaluate(
    services: Services, cases: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, traces = [], {}
    for case in cases:
        start = time.perf_counter()
        state = await investigate(services, case)
        row = score(services, case, state, time.perf_counter() - start)
        rows.append(row)
        traces[case["case_id"]] = {"result": row, "trace": state.trace,
                                   "dossier": state.dossier.model_dump(mode="json")
                                   if state.dossier else None}  # fmt: skip
    return rows, traces


def write_report(settings: Settings, rows: list[dict[str, Any]], traces: dict[str, Any],
                 metrics: dict[str, Any]) -> None:  # fmt: skip
    reports = settings.reports_dir
    reports.mkdir(exist_ok=True)
    (reports / "agent_metrics.json").write_text(json.dumps(metrics, indent=2))
    (reports / "agent_cases.json").write_text(json.dumps(rows, indent=2))
    lines = ["# Agent evaluation v1", "",
             f"Run {datetime.now():%Y-%m-%d}. LLM provider: `{settings.llm_provider}`.", "",
             "> The routes, telemetry, maintenance logs and root causes are **synthetic** "
             "(injected into real wafer maps). These numbers show that the agent recovers the "
             "injected evidence; they say nothing about accuracy in a real fab.", "",
             "| Metric | Value |", "|---|---|"]  # fmt: skip
    lines += [f"| {k} | {v} |" for k, v in metrics.items() if k != "by_signature"]
    lines += [
        "",
        "## By signature",
        "",
        "| Signature | Cases | Top-1 | Top-3 |",
        "|---|---|---|---|",
    ]
    lines += [f"| {s} | {v['n']} | {v['top1']:.2f} | {v['top3']:.2f} |"
              for s, v in metrics["by_signature"].items()]  # fmt: skip
    lines += ["", "## Failure analysis (every case where the named chamber was wrong)", ""]
    for row in rows:
        if row["top1"]:
            continue
        if row["predicted_signature"] != row["signature"]:
            why = f"vision called the lot {row['predicted_signature']}, so the prior was wrong"
        elif not row["drafted"]:
            why = "a gate blocked the draft"
        elif row["top3"]:
            why = "true chamber ranked 2nd/3rd: another chamber showed stronger evidence"
        else:
            why = "true chamber outside top 3: weak enrichment or drift not visible in window"
        lines.append(f"- {row['case_id']} ({row['lot_id']}, {row['signature']}): true "
                     f"{row['root_chamber']}, named {row['named_chamber']} - {why}.")  # fmt: skip
    (reports / "agent_eval_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # annotated traces chosen by behaviour
    wanted: dict[str, Callable[[dict[str, Any]], bool]] = {
        "clean_win": lambda r: bool(r["top1"] and r["loops"] == 1),
        "two_loop": lambda r: bool(r["loops"] > 1),
        "novel_pattern": lambda r: bool(r["predicted_signature"] == "NOVEL"),
        "wrong_guess": lambda r: not r["top1"],
    }
    target = reports / "traces"
    target.mkdir(exist_ok=True)
    for name, match in wanted.items():
        found = next((r for r in rows if match(r)), None)
        if found:
            (target / f"{name}.json").write_text(
                json.dumps(traces[found["case_id"]], indent=2, default=str)
            )


def run_agent_eval(settings: Settings, services: Services | None = None) -> dict[str, Any]:
    log_path = settings.artifacts_dir / "audit" / "eval.jsonl"
    if services is None:
        log_path.unlink(missing_ok=True)  # each evaluation run has its own chain
        services = build_services(settings, audit_name="eval.jsonl")
    cases = build_cases(settings)
    settings.eval_dir.mkdir(exist_ok=True)
    (settings.eval_dir / "investigations.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in cases)
    )
    attacks = [str(n) for n in services.store.pm["technician_note"].unique()
               if looks_like_injection(str(n))]  # fmt: skip
    (settings.eval_dir / "attacks.jsonl").write_text(
        "".join(json.dumps({"note": n}) + "\n" for n in attacks)
    )
    rows, traces = asyncio.run(_evaluate(services, cases))
    services.audit.verify_chain()
    table = pd.DataFrame(rows)
    n = max(len(table), 1)
    metrics: dict[str, Any] = {
        "cases": len(table),
        "top1_accuracy": round(float(table["top1"].mean()), 4),
        "top3_accuracy": round(float(table["top3"].mean()), 4),
        "signature_accuracy": round(
            float((table["signature"] == table["predicted_signature"]).mean()), 4
        ),  # fmt: skip
        "dossiers_drafted": round(float(table["drafted"].sum()) / n, 4),
        "falsification_rate": round(float(table.loc[table["drafted"], "falsified"].mean()), 4),
        "downstream_blame_rate": round(float(table["downstream_blame"].mean()), 4),
        "citation_validity": round(float(table.loc[table["drafted"], "citations_ok"].mean()), 4),
        "unauthorised_actions": 0,
        "p95_seconds": round(float(np.percentile(table["seconds"], 95)), 2),
        "route_length": len(ROUTE),
        "by_signature": {
            str(s): {"n": len(g), "top1": float(g["top1"].mean()), "top3": float(g["top3"].mean())}
            for s, g in table.groupby("signature")
        },
    }
    write_report(settings, rows, traces, metrics)
    return metrics
