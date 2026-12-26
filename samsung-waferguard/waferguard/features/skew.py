"""Per-tool clock offset from PM-end events vs. the chamber pressure step (cross-correlation)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

MAX_LAG_S = 120


def estimate_offset_s(
    ts_ns: npt.NDArray[np.int64],
    pressure: npt.NDArray[np.float64],
    pm_end_ns: npt.NDArray[np.int64],
    max_lag_s: int = MAX_LAG_S,
) -> float:
    """``argmax_tau sum_pm s(t_pm + tau)`` where s is the absolute pressure change.

    ``s`` at time t is the change carried by the first sample at or after t, so the score is flat
    over one sampling period; the middle of the winning plateau is returned. Returns 0 when there
    is nothing to correlate.
    """
    if len(pm_end_ns) == 0 or len(ts_ns) < 2:
        return 0.0
    change = np.abs(np.diff(pressure, prepend=pressure[0]))
    change = np.nan_to_num(change)
    # keep only genuine steps so ordinary noise cannot outvote them
    change = np.where(change > 10 * (np.median(change) + 1e-9), change, 0.0)
    lags = np.arange(-max_lag_s, max_lag_s + 1)
    queries = pm_end_ns[None, :] + lags[:, None] * 1_000_000_000
    position = np.searchsorted(ts_ns, queries, side="left")
    score = change[np.minimum(position, len(ts_ns) - 1)]
    # only count a sample if it is within one period of the query (guards against gaps)
    near = np.abs(ts_ns[np.minimum(position, len(ts_ns) - 1)] - queries) <= 10_000_000_000
    total = np.round((score * near).sum(axis=1), 6)
    if total.max() <= 0:
        return 0.0
    return float(np.median(lags[total >= total.max() * 0.999]))


def correct_clock(ts: pd.Series, offset_s: float) -> pd.Series:
    return ts - pd.Timedelta(seconds=offset_s)
