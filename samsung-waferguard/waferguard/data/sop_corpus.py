"""Generator for a SYNTHETIC stand-in SOP / 8D corpus.

The PRD says the real corpus is supplied by the mentor. Drop that file at
``data/sop/fab_8d_manuals.json`` and this generator is never used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# signature -> (module family, sensors, actions, cause, symptom)
FAULTS: dict[str, tuple[str, list[str], list[str], str, str]] = {
    "Edge-Ring": ("ETCH", ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
                  ["DRY_CLEAN", "INSPECT_FOCUS_RING"], "worn focus ring",
                  "a continuous ring of failing dies at the wafer edge"),
    "Edge-Loc": ("ETCH", ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
                 ["DRY_CLEAN", "INSPECT_FOCUS_RING"], "uneven focus ring erosion",
                 "a localised arc of failing dies at the wafer edge"),
    "Center": ("CVD", ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
               ["INSPECT_SHOWERHEAD", "DRY_CLEAN"], "showerhead temperature drift",
               "a blob of failing dies at the wafer centre"),
    "Donut": ("LITHO", ["HOTPLATE_Z2_C", "HOTPLATE_Z1_C", "HOTPLATE_Z3_C"],
              ["CHECK_BAKE_PLATE"], "bake plate mid-zone temperature offset",
              "a donut of failing dies at mid radius"),
    "Scratch": ("CMP", ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
                ["INSPECT_CMP_HEAD", "INSPECT_HANDLER"], "downforce spikes or handler vibration",
                "a thin line of failing dies"),
    "Loc": ("CVD/ETCH", ["CHMBR_PRESS_mTorr"], ["SEASON_CHAMBER", "DRY_CLEAN"],
            "particle burst from poor seasoning after PM", "a local cluster of failing dies"),
}  # fmt: skip
SCRAP_COST_WEIGHTS = {"Scratch": 5, "Donut": 4, "Edge-Ring": 3, "Center": 3, "Loc": 2,
                      "Edge-Loc": 2, "none": 1}  # fmt: skip

_SOP_IDS = {"ETCH": 110, "CVD": 210, "LITHO": 310, "CMP": 410, "HANDLING": 510, "GEN": 900}
_PRIMARY = {
    "SOP-ETCH-114": ("ETCH", "Focus ring wear and edge uniformity limits", "Edge-Ring"),
    "SOP-ETCH-118": ("ETCH", "Arc-shaped edge loss and focus ring seating", "Edge-Loc"),
    "SOP-CVD-212": ("CVD", "Showerhead thermal control and centre uniformity", "Center"),
    "SOP-LITHO-311": ("LITHO", "Bake plate zone matching", "Donut"),
    "SOP-CMP-412": ("CMP", "Downforce stability and scratch response", "Scratch"),
    "SOP-HANDLING-511": ("CMP", "Wafer handler vibration limits", "Scratch"),
    "SOP-CVD-216": ("CVD", "Post-PM seasoning and particle control (CVD)", "Loc"),
    "SOP-ETCH-121": ("ETCH", "Post-PM seasoning and particle control (etch)", "Loc"),
}
_LIMITS = {
    "Edge-Ring": "If edge etch-rate non-uniformity exceeds 4% or RF forward power std over "
    "15 min exceeds 1.5% of setpoint, inspect the focus ring.",
    "Edge-Loc": "If reflected RF power drifts upward while RF forward power is unstable, check "
    "focus ring seating and RF_HOURS against the wear limit.",
    "Center": "If SHOWERHEAD_TEMP_C drifts more than 2 C from setpoint or CHMBR_PRESS_mTorr "
    "steps after PM, inspect the showerhead.",
    "Donut": "If HOTPLATE_Z2_C deviates from the mean of HOTPLATE_Z1_C and HOTPLATE_Z3_C by "
    "more than 0.6 C, stop dispatch to the bake plate and verify calibration.",
    "Scratch": "If CMP_DOWNFORCE_psi shows spikes or ROBOT_ARM_VIB_g shows bursts, inspect the "
    "polishing head, retaining ring and handler end effector.",
    "Loc": "If CHMBR_PRESS_mTorr spikes within 6 h of PM end, treat as a particle burst and "
    "repeat seasoning.",
}
_GENERIC = [
    ("Daily qualification checks", "Run the monitor wafer and record results before release."),
    ("Preventive maintenance intervals", "Wet clean every 300-450 RF hours and dry clean every "
     "40-60 h. Record replaced parts and the chamber restart time."),
    ("Lot hold and release rules", "A lot hold needs both a cohort yield loss and a sensor drift "
     "on the same chamber, and the approval of an engineer."),
    ("Sensor data quality", "Gaps longer than 30 s are reported as missing and never filled "
     "with zero. Check tool clock offset against MES weekly."),
    ("Restart after abort", "After an aborted run, inspect the chamber and run a seasoning "
     "recipe before production."),
    ("Consumable life tracking", "Track pad, ring and showerhead life and replace before the "
     "rated limit."),
]  # fmt: skip


def _section(doc_id: str, number: int, text: str, signatures: list[str], sensors: list[str],
             actions: list[str]) -> dict[str, Any]:  # fmt: skip
    return {"section_id": f"{doc_id}.{number}", "text": text, "signatures": signatures,
            "sensors": sensors, "actions": actions}  # fmt: skip


def generate_corpus() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for doc_id, (module, title, signature) in _PRIMARY.items():
        _, sensors, actions, cause, symptom = FAULTS[signature]
        sensors = [s for s in sensors if not (doc_id == "SOP-HANDLING-511" and "CMP_" in s)]
        sections = [
            _section(
                doc_id,
                1,
                f"{title}. Scope: {module} chambers. Signature {signature}: "
                f"{symptom}. Typical cause: {cause}.",
                [signature],
                sensors,
                [],
            ),  # fmt: skip
            _section(
                doc_id,
                2,
                f"Detection for {signature}: compare cohort lots through the same "
                "chamber within 4 h against baseline and check " + ", ".join(sensors) + ".",
                [signature],
                sensors,
                [],
            ),  # fmt: skip
            _section(doc_id, 3, _LIMITS[signature], [signature], sensors, actions),
            _section(
                doc_id,
                4,
                f"Containment for {signature}: hold queued lots only with two "
                "independent pieces of evidence; then " + ", ".join(actions) + ".",
                [signature],
                sensors,
                actions,
            ),  # fmt: skip
        ]
        docs.append({"doc_id": doc_id, "doc_type": "SOP", "module": module, "title": title,
                     "sections": sections, "related_8d": []})  # fmt: skip

    for module in ("ETCH", "CVD", "LITHO", "CMP", "HANDLING"):
        real = "CMP" if module == "HANDLING" else module
        count = 3 if module == "HANDLING" else 6
        for i, (title, text) in enumerate(_GENERIC[:count]):
            doc_id = f"SOP-{module}-{_SOP_IDS[module] + 20 + i}"
            sections = [_section(doc_id, 1, f"{real} {title.lower()}. {text}", [], [], [])]
            docs.append({"doc_id": doc_id, "doc_type": "SOP", "module": real,
                         "title": f"{real} {title}",
                         "sections": sections, "related_8d": []})  # fmt: skip

    docs.append({
        "doc_id": "SOP-GEN-900", "doc_type": "SOP", "module": "GEN",
        "title": "Unrecognised wafer signature procedure", "related_8d": [],
        "sections": [_section("SOP-GEN-900", 1, "When a wafer map matches no known signature "
                              "(novel pattern), do not force a class. Send the lot to engineer "
                              "review and monitor suspect chambers.", ["NOVEL"], [],
                              ["ENGINEER_REVIEW", "MONITOR"])],  # fmt: skip
    })  # fmt: skip

    number = 300
    by_signature = {sig: doc for doc, (_, _, sig) in _PRIMARY.items() if doc != "SOP-HANDLING-511"}
    for round_index in range(7):
        for signature, (family, sensors, actions, cause, symptom) in FAULTS.items():
            module = family.split("/")[round_index % len(family.split("/"))]
            number += 17 if signature == "Edge-Ring" and round_index == 0 else 7
            doc_id = f"8D-2025-{number:04d}"
            body = (
                f"D2: {symptom} ({signature}) on several wafers. D4: root cause {cause} on a "
                f"{module} chamber, shown by {', '.join(sensors)}. D5: {', '.join(actions)}. "
                f"D6: yield recovered after {2 + round_index} days of monitoring."
            )
            docs.append({
                "doc_id": doc_id, "doc_type": "8D", "module": module,
                "title": f"{signature} excursion traced to {cause}", "related_8d": [],
                "sections": [_section(doc_id, 1, body, [signature], sensors, actions)],
            })  # fmt: skip
            primary = by_signature.get(signature)
            for doc in docs:
                if doc["doc_id"] == primary and len(doc["related_8d"]) < 3:
                    doc["related_8d"].append(doc_id)
    return docs


def ensure_corpus(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(generate_corpus(), indent=1), encoding="utf-8")
    loaded: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return loaded
