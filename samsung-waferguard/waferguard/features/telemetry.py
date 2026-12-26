"""Skew correction, rolling drift features, merge_asof alignment and yield pivots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from waferguard.config import Settings
from waferguard.features.skew import correct_clock, estimate_offset_s

log = structlog.get_logger("waferguard")

MODULES = ("ETCH", "CVD", "LITHO", "CMP")
FEATURES = ("rf_cv15", "rf_refl_dev60", "press_spike_rate60", "press_dev60",
            "throttle_dev60", "esc_dev60", "he_dev60", "showerhead_dev60",
            "hotplate_delta60", "downforce_spike_rate60", "vib_burst_rate60",
            "rf_hours")  # fmt: skip
# smallest spread treated as meaningful, so near-constant features do not explode into huge z
SCALE_FLOOR = {"rf_cv15": 1e-3, "rf_refl_dev60": 0.5, "press_spike_rate60": 0.005,
               "press_dev60": 0.2, "throttle_dev60": 0.2, "esc_dev60": 0.1, "he_dev60": 0.1,
               "showerhead_dev60": 0.3, "hotplate_delta60": 0.08,
               "downforce_spike_rate60": 0.005, "vib_burst_rate60": 0.005}  # fmt: skip
TOLERANCE = pd.Timedelta("30s")
SUMMARY_COLUMNS = [f"{module}__{feature}" for module in MODULES for feature in FEATURES]


ROW_GROUP = 20_000


def robust_z(values: pd.Series, floor: float = 1e-6) -> pd.Series:
    median = values.median()
    mad = (values - median).abs().median() * 1.4826
    out: pd.Series = (values - median) / max(float(mad), floor)
    return out


def chamber_features(frame: pd.DataFrame, pm: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Features for one chamber on the MES clock. Returns (features, estimated offset seconds)."""
    frame = frame.sort_values("ts", ignore_index=True)
    offset = estimate_offset_s(
        frame["ts"].dt.as_unit("ns").astype("int64").to_numpy(),
        frame["CHMBR_PRESS_mTorr"].to_numpy(np.float64),
        pm["end_ts"].dt.as_unit("ns").astype("int64").to_numpy(),
    )
    ts = correct_clock(frame["ts"], offset)
    sensors = frame.drop(columns=["chamber_id", "ts"]).astype(np.float64)
    # only the sensors this module actually has count towards "missing"
    flags = sensors.loc[:, sensors.notna().any()].isna()
    sensors = sensors.ffill(limit=3)  # <= 30 s; longer gaps stay NaN (never zero-filled)
    sensors.index = pd.DatetimeIndex(ts)

    # samples taken while the chamber was open for PM are not process data
    starts = pm["start_ts"].dt.as_unit("ns").astype("int64").to_numpy()
    ends = pm["end_ts"].dt.as_unit("ns").astype("int64").to_numpy()
    now = ts.dt.as_unit("ns").astype("int64").to_numpy()
    in_pm = np.zeros(len(now), dtype=bool)
    if len(starts):
        order = np.argsort(starts)
        latest_end = np.maximum.accumulate(ends[order])
        position = np.searchsorted(starts[order], now, side="right") - 1
        margin = 30_000_000_000
        in_pm = (position >= 0) & (now <= latest_end[np.maximum(position, 0)] + margin)
    process = sensors.mask(np.broadcast_to(in_pm[:, None], sensors.shape))

    def column(name: str) -> pd.Series:
        if name in process:
            return process[name]
        return pd.Series(np.nan, index=process.index)

    def deviation(name: str) -> pd.Series:
        series = column(name)
        out: pd.Series = series.rolling("60min", min_periods=30).mean() - series.median()
        return out

    def spike_rate(name: str, threshold: float) -> pd.Series:
        series = column(name)
        if series.isna().all():
            return series
        hit = (robust_z(series).abs() > threshold).astype(float).where(series.notna())
        return hit.rolling("60min", min_periods=30).mean()

    rf = column("RF_FWD_PWR_W").rolling("15min", min_periods=30)
    hotplate = column("HOTPLATE_Z2_C") - (column("HOTPLATE_Z1_C") + column("HOTPLATE_Z3_C")) / 2
    out = pd.DataFrame(
        {
            "rf_cv15": rf.std() / rf.mean(),
            "rf_refl_dev60": deviation("RF_REFL_PWR_W"),
            "press_spike_rate60": spike_rate("CHMBR_PRESS_mTorr", 6.0),
            "press_dev60": deviation("CHMBR_PRESS_mTorr"),
            "throttle_dev60": deviation("THROTTLE_VALVE_POS_pct"),
            "esc_dev60": deviation("ESC_TEMP_C"),
            "he_dev60": deviation("HE_BACKSIDE_PRESS_Torr"),
            "showerhead_dev60": deviation("SHOWERHEAD_TEMP_C"),
            "hotplate_delta60": hotplate.rolling("60min", min_periods=30).mean(),
            "downforce_spike_rate60": spike_rate("CMP_DOWNFORCE_psi", 5.0),
            "vib_burst_rate60": spike_rate("ROBOT_ARM_VIB_g", 6.0),
            "rf_hours": sensors["RF_HOURS"],
        },
        index=process.index,
    )
    for name, floor in SCALE_FLOOR.items():
        if not out[name].isna().all():
            out[f"z_{name}"] = robust_z(out[name], floor)
        else:
            out[f"z_{name}"] = np.nan
    out["z_rf_hours"] = (out["rf_hours"] - 300.0) / 100.0
    out["missing_fraction"] = flags.mean(axis=1).to_numpy()
    out = out.astype(np.float32)
    out.index.name = "ts"
    return out.reset_index(), offset


def align_steps(steps: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach the chamber state at each step's midpoint; unmatched rows are counted and logged."""
    left = steps.assign(chamber_id=steps["chamber_id"].astype(str)).sort_values("mid_ts")
    right = features.assign(chamber_id=features["chamber_id"].astype(str)).sort_values("ts")
    right["matched_ts"] = right["ts"]
    merged = pd.merge_asof(
        left,
        right,
        left_on="mid_ts",
        right_on="ts",
        by="chamber_id",
        tolerance=TOLERANCE,
        direction="nearest",
    )
    unmatched = int(merged["matched_ts"].isna().sum())
    log.info("merge_asof", rows=len(merged), unmatched=unmatched)
    merged.attrs["unmatched"] = unmatched
    return merged


def yield_pivot(steps: pd.DataFrame, lots: pd.DataFrame) -> pd.DataFrame:
    """Weekly lot yield per chamber and its deviation from the module's weekly mean."""
    joined = steps[["lot_id", "module", "chamber_id", "track_in_ts"]].merge(
        lots[["lot_id", "lot_yield"]], on="lot_id"
    )
    joined["week"] = joined["track_in_ts"].dt.strftime("%G-W%V")
    joined["delta"] = joined["lot_yield"] - joined.groupby(["module", "week"], observed=True)[
        "lot_yield"
    ].transform("mean")
    return joined.pivot_table(
        index=["module", "chamber_id"],
        columns="week",
        values="delta",
        aggfunc="mean",
        observed=True,
    )


def downcast(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for name in out.columns:
        series = out[name]
        if series.dtype == np.float64:
            out[name] = series.astype(np.float32)
        elif series.dtype == np.int64:
            out[name] = pd.to_numeric(series, downcast="integer")
        elif (
            series.dtype == object or isinstance(series.dtype, pd.StringDtype)
        ) and series.nunique() < 0.5 * len(series):
            out[name] = series.astype("category")
    return out


def memory_mb(frame: pd.DataFrame) -> float:
    return float(frame.memory_usage(deep=True).sum()) / 1e6


def build_telemetry_features(settings: Settings) -> dict[str, float]:
    out = settings.processed_dir
    pm = pd.read_parquet(out / "pm_maintenance_logs.parquet")
    steps = pd.read_parquet(out / "tool_routing_steps.parquet")
    lots = pd.read_parquet(out / "wafer_lots.parquet")
    feature_dir = out / "chamber_features"
    feature_dir.mkdir(exist_ok=True)

    offsets: list[dict[str, object]] = []
    aligned: list[pd.DataFrame] = []
    memory_before = memory_after = 0.0
    for part in sorted((out / "chamber_telemetry").glob("*.parquet")):
        chamber = part.stem
        raw = pd.read_parquet(part)
        naive = raw.assign(chamber_id=raw["chamber_id"].astype(object))
        naive = naive.astype({c: np.float64 for c in naive.select_dtypes("float32").columns})
        memory_before += memory_mb(naive)
        memory_after += memory_mb(downcast(naive))
        features, offset = chamber_features(raw, pm[pm["chamber_id"] == chamber])
        offsets.append({"chamber_id": chamber, "estimated_offset_s": offset})
        features.insert(0, "chamber_id", chamber)
        features.to_parquet(
            feature_dir / f"{chamber}.parquet", index=False, row_group_size=ROW_GROUP
        )

        own = steps[steps["chamber_id"] == chamber].copy()
        own_offset = pd.Timedelta(seconds=offset)
        own["mid_ts"] = own["track_in_ts"] + (own["track_out_ts"] - own["track_in_ts"]) / 2
        own["mid_ts"] -= own_offset
        aligned.append(align_steps(own, features))

    pd.DataFrame(offsets).to_parquet(out / "clock_offsets_estimated.parquet", index=False)
    merged = pd.concat(aligned, ignore_index=True)
    z_columns = [f"z_{name}" for name in FEATURES]
    long = merged[["lot_id", "module", *z_columns]].astype({"lot_id": str, "module": str})
    grouped = pd.DataFrame(long.groupby(["lot_id", "module"])[z_columns].mean())
    wide = pd.DataFrame(grouped.unstack("module"))
    names = [(str(pair[0]), str(pair[1])) for pair in wide.columns.to_list()]
    wide.columns = pd.Index([f"{module}__{z.removeprefix('z_')}" for z, module in names])
    summary = wide.reindex(columns=SUMMARY_COLUMNS).astype(np.float32).reset_index()
    summary.to_parquet(out / "lot_sensor_summary.parquet", index=False)

    index = pd.read_parquet(out / "wafer_maps_index.parquet", columns=["wafer_id", "lot_id"])
    wafer = index.merge(summary, on="lot_id", how="left", validate="many_to_one")
    wafer.to_parquet(out / "wafer_sensor_summary.parquet", index=False)
    yield_pivot(steps, lots).to_parquet(out / "chamber_yield_pivot.parquet")

    stats = {
        "telemetry_rows_mb_before": memory_before,
        "telemetry_rows_mb_after": memory_after,
        "memory_saving": 1 - memory_after / max(memory_before, 1e-9),
        "merge_unmatched": float(sum(a.attrs.get("unmatched", 0) for a in aligned)),
        "merge_rows": float(len(merged)),
    }
    return stats


def load_features(
    feature_dir: Path,
    chamber_id: str,
    columns: list[str] | None = None,
    between: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Read a chamber's features; `between` prunes to the row groups of one time window."""
    filters = None
    if between is not None:
        filters = [("ts", ">=", between[0]), ("ts", "<=", between[1])]
    return pd.read_parquet(feature_dir / f"{chamber_id}.parquet", columns=columns, filters=filters)
