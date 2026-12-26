"""Schema checks for the fab-context tables."""

from __future__ import annotations

import pandas as pd

REQUIRED: dict[str, set[str]] = {
    "wafer_lots": {
        "lot_id",
        "product",
        "n_wafers",
        "start_ts",
        "test_ts",
        "lot_yield",
        "dominant_pattern",
    },  # fmt: skip
    "tool_routing_steps": {
        "lot_id",
        "step_seq",
        "step_name",
        "module",
        "chamber_id",
        "track_in_ts",
        "track_out_ts",
    },  # fmt: skip
    "chamber_telemetry": {"chamber_id", "ts", "RF_FWD_PWR_W", "CHMBR_PRESS_mTorr", "RF_HOURS"},
    "pm_maintenance_logs": {
        "pm_id",
        "chamber_id",
        "pm_type",
        "start_ts",
        "end_ts",
        "parts_replaced",
        "technician_note",
    },  # fmt: skip
}


def validate_table(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED[name] - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    if name == "tool_routing_steps" and not (frame["track_out_ts"] > frame["track_in_ts"]).all():
        raise ValueError(f"{name}: track_out_ts must be after track_in_ts")
    if name == "wafer_lots" and frame["lot_id"].duplicated().any():
        raise ValueError(f"{name}: lot_id must be unique")
    return frame
