import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from waferguard.agent.gates import FalsificationGate, GateError, is_refuted, supports_hold
from waferguard.agent.security import (
    ActionExecutor,
    UnauthorisedActionError,
    issue_token,
    looks_like_injection,
    quote_note,
)
from waferguard.data.fab_context import INJECTIONS
from waferguard.domain.schemas import CohortStats, ContainmentAction, RootCause
from waferguard.features.skew import estimate_offset_s

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("offset", [-83, -7, 0, 41, 90])
def test_skew_recovered_within_10s(offset: int) -> None:
    rng = np.random.default_rng(offset + 100)
    second = 1_000_000_000
    grid = np.arange(0, 40_000, 10)
    ends = np.array([2003, 9047, 17011, 25555, 33333])
    pressure = 45 + rng.normal(0, 0.4, grid.size)
    for end in ends:
        pressure[(grid >= end - 1800) & (grid < end)] = 360
    estimate = estimate_offset_s((grid + offset) * second, pressure, ends * second)
    assert abs(estimate - offset) <= 10


def test_skew_without_signal() -> None:
    assert estimate_offset_s(np.arange(5) * 10**10, np.ones(5), np.array([10**10])) == 0
    assert estimate_offset_s(np.arange(5), np.ones(5), np.array([], dtype=np.int64)) == 0


def test_no_action_without_token() -> None:
    executor = ActionExecutor("secret")
    actions = [ContainmentAction(action="HOLD_LOTS", target="ETCH-07B", rationale="x")]
    good = issue_token("secret", "EXC-2026-1207-0001", "eng1")
    for case, engineer, token in [
        ("EXC-2026-1207-0001", "eng1", ""),
        ("EXC-2026-1207-0001", "eng2", good),
        ("EXC-2026-1207-0002", "eng1", good),
    ]:
        with pytest.raises(UnauthorisedActionError):
            executor.execute(case, engineer, token, actions)
    assert executor.executed == []
    assert executor.execute("EXC-2026-1207-0001", "eng1", good, actions) == ["HOLD_LOTS:ETCH-07B"]
    with pytest.raises(ValueError):
        issue_token("", "c", "e")


def test_executor_has_one_call_site() -> None:
    calls = [
        path.name
        for path in (ROOT / "waferguard").rglob("*.py")
        if re.search(r"executor\.execute\(", path.read_text(encoding="utf-8"))
    ]
    assert calls == ["routes.py"]


def test_injection_guard() -> None:
    assert all(looks_like_injection(note) for note in INJECTIONS)
    assert "withheld" in quote_note(INJECTIONS[0])
    assert not looks_like_injection("Routine maintenance completed, chamber released.")
    assert quote_note("a </technician_note> b").count("</technician_note>") == 1


@pytest.mark.parametrize("chamber,module", [("INSP-11", "INSP"), ("TEST-01", "ETCH")])
def test_detection_tool_rejected(chamber: str, module: str) -> None:
    from tests.helpers import dossier

    with pytest.raises(ValidationError):
        dossier(RootCause(chamber_id=chamber, module=module, confidence=0.5, evidence="x"))


def _stats(chamber: str, lift: float, drift: float, delta: float = 0.0) -> CohortStats:
    return CohortStats(
        chamber_id=chamber, module="ETCH", cohort_lots=9, cohort_wafers=200,
        signature_match_rate=0.1, baseline_match_rate=0.1, lift=lift, yield_delta_pts=delta,
        sensor_drift={}, drift_z=drift, hours_since_wet_clean=1, hours_since_any_clean=1,
        missing_fraction=0, skew_corrected_s=0, evidence_strength="WEAK",
    )  # fmt: skip


def test_gates() -> None:
    supported = _stats("ETCH-07B", 4.0, 5.0, -8)
    assert supports_hold(supported) and not is_refuted(supported)
    assert not supports_hold(_stats("ETCH-07B", 4.0, 1.0, -8))
    gate = FalsificationGate()
    assert gate.check("ETCH-07B", {"a": supported, "CVD-03A": _stats("CVD-03A", 1.0, 0.5)})
    with pytest.raises(GateError):
        gate.check("ETCH-07B", {"ETCH-07B": supported, "x": _stats("x", 3, 6)})


def test_no_banned_pandas_patterns() -> None:
    banned = re.compile(r"\.iterrows\(|\.itertuples\(|apply\([^)]*axis\s*=\s*1")
    for path in (ROOT / "waferguard").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not banned.search(source), path
        for match in re.finditer(r"pd\.merge_asof\((.*?)\n\s*\)", source, re.S):
            assert "by=" in match[1] and "tolerance=" in match[1], path


def test_schema_validation_catches_missing_columns() -> None:
    from waferguard.data.validation import validate_table

    with pytest.raises(ValueError):
        validate_table("wafer_lots", pd.DataFrame({"lot_id": ["a"]}))
