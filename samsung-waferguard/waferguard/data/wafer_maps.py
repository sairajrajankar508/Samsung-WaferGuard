"""Resize WM-811K maps to 64x64x3 and write a memmap plus a parquet index."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.config import KNOWN_CLASSES, MAP_SIZE, ZERO_DAY_CLASSES, Settings

UInt8 = npt.NDArray[np.uint8]


def resize_nearest(stack: UInt8, size: int = MAP_SIZE) -> UInt8:
    """Nearest-neighbour resize of ``[n, h, w]`` maps; die states are never blended."""
    _, h, w = stack.shape
    rows = ((np.arange(size) + 0.5) * h / size).astype(np.intp)
    cols = ((np.arange(size) + 0.5) * w / size).astype(np.intp)
    out: UInt8 = stack[:, rows[:, None], cols[None, :]]
    return out


def build_channels(resized: UInt8) -> UInt8:
    """``[n, 64, 64]`` die states -> ``[n, 3, 64, 64]`` (pass, fail, radial mask)."""
    n, size, _ = resized.shape
    centre = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.hypot(xx - centre, yy - centre).astype(np.float32)
    inside = resized > 0
    r_max = np.where(inside, radius, 0).reshape(n, -1).max(axis=1)
    r_hat = radius[None] / np.maximum(r_max, 1)[:, None, None]
    out = np.zeros((n, 3, size, size), dtype=np.uint8)
    out[:, 0] = resized == 1
    out[:, 1] = resized == 2
    # floor at 1 so the central die stays distinguishable from "outside the wafer"
    out[:, 2] = np.where(inside, np.clip(np.rint(r_hat * 255), 1, 255), 0)
    return out


def _flat_label(value: Any) -> str:
    array = np.asarray(value).ravel()
    return str(array[0]) if array.size else "unlabelled"


def assign_splits(index: pd.DataFrame, seed: int) -> pd.Series:
    """Lot-disjoint 70/15/15 split; zero-day classes are held out entirely."""
    lots = np.sort(index["lot_id"].unique())
    order = np.random.default_rng(seed).permutation(len(lots))
    rank = pd.Series(order / len(lots), index=lots)
    position = index["lot_id"].map(rank).to_numpy()
    split = np.select([position < 0.70, position < 0.85], ["train", "val"], "test")
    split = np.where(index["failure_type"].isin(ZERO_DAY_CLASSES), "zero_day", split)
    return pd.Series(split, index=index.index, dtype="category")


def build_wafer_maps(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Write ``wafer_maps.npy`` for every labelled wafer and return the index."""
    labels = frame["failureType"].map(_flat_label)
    keep = labels.isin((*KNOWN_CLASSES, *ZERO_DAY_CLASSES))
    data = frame.loc[keep]
    labels = labels.loc[keep]
    lot = data["lotName"].astype(str)
    number = data["waferIndex"].astype(int).astype(str).str.zfill(2)
    shapes = data["waferMap"].map(np.shape)

    index = pd.DataFrame(
        {
            "wafer_id": (lot + "-W" + number).to_numpy(),
            "lot_id": lot.to_numpy(),
            "row": np.arange(len(data), dtype=np.int32),
            "failure_type": pd.Categorical(labels.to_numpy()),
            "orig_h": shapes.str[0].to_numpy(np.int16),
            "orig_w": shapes.str[1].to_numpy(np.int16),
        }
    )
    if index["wafer_id"].duplicated().any():
        raise ValueError("duplicate wafer_id in source data")

    out_dir = settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    memmap = np.lib.format.open_memmap(
        out_dir / "wafer_maps.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(index), 3, MAP_SIZE, MAP_SIZE),
    )
    maps = data["waferMap"].to_numpy()
    die_count = np.zeros(len(index), dtype=np.int32)
    fail_ratio = np.zeros(len(index), dtype=np.float32)
    # one vectorised resize per distinct original shape
    for positions in index.groupby(["orig_h", "orig_w"]).indices.values():
        for start in range(0, len(positions), 4000):
            rows = positions[start : start + 4000]
            stack = np.stack(list(maps[rows])).astype(np.uint8)
            dies = (stack > 0).sum(axis=(1, 2))
            die_count[rows] = dies
            fail_ratio[rows] = (stack == 2).sum(axis=(1, 2)) / np.maximum(dies, 1)
            memmap[rows] = build_channels(resize_nearest(stack))
    memmap.flush()

    index["die_count"] = die_count
    index["fail_ratio"] = fail_ratio
    die_size = data["dieSize"] if "dieSize" in data else pd.Series(die_count, index=data.index)
    index["die_size"] = die_size.to_numpy(np.float32)
    index["split"] = assign_splits(index, settings.seed)
    index.to_parquet(out_dir / "wafer_maps_index.parquet", index=False)
    return index


def export_npz(settings: Settings, limit: int | None = None) -> None:
    """Compressed (X, y, wafer_id) copy for sharing; training never reads it."""
    index = pd.read_parquet(settings.processed_dir / "wafer_maps_index.parquet")[:limit]
    maps = np.load(settings.processed_dir / "wafer_maps.npy", mmap_mode="r")
    np.savez_compressed(
        settings.processed_dir / "wafer_maps.npz",
        X=maps[: len(index)],
        y=index["failure_type"].astype(str).to_numpy(dtype="U9"),
        wafer_id=index["wafer_id"].to_numpy(dtype="U32"),
    )
