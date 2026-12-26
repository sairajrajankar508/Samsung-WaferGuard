"""Cohort evidence for one chamber and time window."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pandas as pd

from waferguard.config import TZ, Settings
from waferguard.core.decorators import circuit_breaker, timed
from waferguard.domain.schemas import CohortStats, Strength
from waferguard.features.telemetry import load_features

RELEVANT: dict[str, tuple[str, ...]] = {
    "Edge-Ring": ("rf_cv15", "rf_refl_dev60"),
    "Edge-Loc": ("rf_cv15", "rf_refl_dev60"),
    "Center": ("showerhead_dev60", "press_dev60"),
    "Donut": ("hotplate_delta60",),
    "Scratch": ("downforce_spike_rate60", "vib_burst_rate60"),
    "Loc": ("press_spike_rate60",),
}
ALL_DRIFT = tuple(dict.fromkeys(name for names in RELEVANT.values() for name in names))
DRIFT_Z = 3.0
FEATURE_COLUMNS = ["ts", *(f"z_{name}" for name in ALL_DRIFT), "missing_fraction", "rf_hours"]


def evidence_strength(lots: int, lift: float, drift_z: float, missing: float) -> Strength:
    if lots < 3 or missing > 0.3:
        return "INSUFFICIENT"
    drifting = drift_z >= DRIFT_Z
    if drifting and lift >= 2.0:
        return "STRONG"
    if drifting and lift >= 1.2:
        return "MODERATE"
    if drifting or lift > 1.2:
        return "WEAK"
    return "NONE"


class ParquetTelemetryStore:
    """Pre-indexed, read-only view over the processed tables."""

    def __init__(self, settings: Settings) -> None:
        out = settings.processed_dir
        self.feature_dir = out / "chamber_features"
        lots = pd.read_parquet(out / "wafer_lots.parquet")
        lots = lots.astype({"lot_id": str, "dominant_pattern": str})
        steps = pd.read_parquet(out / "tool_routing_steps.parquet")
        steps = steps.astype({"lot_id": str, "chamber_id": str, "module": str, "step_name": str})
        offsets = pd.read_parquet(out / "clock_offsets_estimated.parquet")
        self.offsets = dict(zip(offsets["chamber_id"], offsets["estimated_offset_s"], strict=True))
        shift = pd.to_timedelta(steps["chamber_id"].map(self.offsets).fillna(0), unit="s")
        steps["track_in_ts"] -= shift
        steps["track_out_ts"] -= shift
        steps["mid_ts"] = steps["track_in_ts"] + (steps["track_out_ts"] - steps["track_in_ts"]) / 2
        pm = pd.read_parquet(out / "pm_maintenance_logs.parquet")
        self.pm = pm.astype({"chamber_id": str, "pm_type": str}).sort_values("end_ts")
        self.lots = lots.set_index("lot_id", drop=False)
        self.steps = steps
        self.baseline_rate = lots["dominant_pattern"].value_counts(normalize=True).to_dict()
        self.baseline_yield = float(lots["lot_yield"].mean())
        joined = steps[["chamber_id", "module", "mid_ts", "lot_id"]].merge(
            lots[["lot_id", "dominant_pattern", "lot_yield", "n_wafers"]], on="lot_id"
        )
        self._by_chamber = {
            str(chamber): group.sort_values("mid_ts", ignore_index=True)
            for chamber, group in joined.groupby("chamber_id")
        }
        self._by_lot = dict(tuple(steps.groupby("lot_id", sort=False)))

    def route(self, lot_id: str) -> pd.DataFrame:
        if lot_id not in self._by_lot:
            raise KeyError(f"unknown lot_id {lot_id!r}")
        return self._by_lot[lot_id].sort_values("step_seq")

    def cohort_sync(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta,
        signature: str,
        exclude_lot: str = "",
    ) -> CohortStats:
        if chamber_id not in self._by_chamber:
            raise KeyError(f"no process history for chamber {chamber_id!r}")
        table = self._by_chamber[chamber_id]
        center = pd.Timestamp(center_ts)
        center = center.tz_localize(TZ) if center.tzinfo is None else center.tz_convert(TZ)
        low, high = center - window, center + window
        start = table["mid_ts"].searchsorted(low, side="left")
        stop = table["mid_ts"].searchsorted(high, side="right")
        cohort = table.iloc[start:stop]
        cohort = cohort[cohort["lot_id"] != exclude_lot].drop_duplicates("lot_id")

        lots = len(cohort)
        match = float((cohort["dominant_pattern"] == signature).mean()) if lots else 0.0
        baseline = float(self.baseline_rate.get(signature, 0.0))
        lift = match / baseline if baseline > 0 else 0.0
        delta = (float(cohort["lot_yield"].mean()) - self.baseline_yield) * 100 if lots else 0.0

        features = load_features(
            self.feature_dir, chamber_id, columns=FEATURE_COLUMNS, between=(low, high)
        )
        names = RELEVANT.get(signature, ALL_DRIFT)
        drift: dict[str, float] = {}
        for name in ALL_DRIFT:
            values = features[f"z_{name}"].abs()
            if values.notna().any():
                drift[name] = round(float(values.quantile(0.9)), 2)
        drift_z = max((drift.get(name, 0.0) for name in names), default=0.0)
        missing = float(features["missing_fraction"].mean()) if len(features) else 1.0

        rf = features["rf_hours"].dropna()
        hours_wet = float(rf.iloc[len(rf) // 2]) if len(rf) else None
        cleans = self.pm[(self.pm["chamber_id"] == chamber_id) & (self.pm["end_ts"] <= center)]
        cleans = cleans[cleans["pm_type"].str.endswith("CLEAN")]
        since = (center - cleans["end_ts"].iloc[-1]).total_seconds() / 3600 if len(cleans) else None
        return CohortStats(
            chamber_id=chamber_id,
            module=str(table["module"].iloc[0]),
            cohort_lots=lots,
            cohort_wafers=int(cohort["n_wafers"].sum()),
            signature_match_rate=round(match, 4),
            baseline_match_rate=round(baseline, 4),
            lift=round(lift, 2),
            yield_delta_pts=round(delta, 2),
            sensor_drift=drift,
            drift_z=round(drift_z, 2),
            hours_since_wet_clean=hours_wet,
            hours_since_any_clean=None if since is None else round(since, 1),
            missing_fraction=round(missing, 4),
            skew_corrected_s=float(self.offsets.get(chamber_id, 0.0)),
            evidence_strength=evidence_strength(lots, lift, drift_z, missing),
        )

    @timed(400)
    @circuit_breaker(failure_threshold=3, recovery_s=30)
    async def cohort(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta,
        signature: str,
        exclude_lot: str = "",
    ) -> CohortStats:
        return await asyncio.to_thread(
            self.cohort_sync, chamber_id, center_ts, window, signature, exclude_lot
        )
