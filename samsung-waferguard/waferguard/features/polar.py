"""Polar geometry, radial/angular densities and line-ness (fully vectorised).

Each feature family is a ``FeatureExtractor`` strategy; adding one means appending to
``EXTRACTORS`` without touching the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.config import MAP_SIZE, Settings
from waferguard.core.concurrency import map_spans
from waferguard.core.protocols import FeatureExtractor

N_RADIAL = 10
N_ANGULAR = 16
Float = npt.NDArray[np.float64]


def polar_coords(
    rows: npt.ArrayLike, cols: npt.ArrayLike, cx: float, cy: float
) -> tuple[Float, Float]:
    """``x = j - cx``, ``y = cy - i``; returns (r, theta in (-pi, pi]) with theta=0 at r=0."""
    x = np.asarray(cols, dtype=np.float64) - cx
    y = cy - np.asarray(rows, dtype=np.float64)
    r = np.hypot(x, y)
    theta = np.where(r == 0, 0.0, np.arctan2(y + 0.0, x))
    theta = np.where(theta <= -np.pi, np.pi, theta)
    return r, theta


def angular_bin(theta: npt.ArrayLike, n_bins: int = N_ANGULAR) -> npt.NDArray[np.int64]:
    """Sectors over (-pi, pi]; theta = pi lands in the last sector."""
    scaled = (np.asarray(theta) + np.pi) / (2 * np.pi) * n_bins
    out: npt.NDArray[np.int64] = np.clip(np.ceil(scaled).astype(np.int64) - 1, 0, n_bins - 1)
    return out


def _grid() -> tuple[Float, Float]:
    rows, cols = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE]
    return rows.ravel().astype(np.float64), cols.ravel().astype(np.float64)


def _binned_density(
    bins: npt.NDArray[np.int64],
    fail: npt.NDArray[np.bool_],
    die: npt.NDArray[np.bool_],
    n_bins: int,
) -> Float:
    """failing dies / all dies per bin; empty bins give 0 (never divides by zero)."""
    n = fail.shape[0]
    flat = (bins + n_bins * np.arange(n)[:, None]).ravel()
    fails = np.bincount(flat, weights=fail.ravel(), minlength=n * n_bins)
    dies = np.bincount(flat, weights=die.ravel(), minlength=n * n_bins)
    density = np.divide(fails, dies, out=np.zeros_like(fails), where=dies > 0)
    return density.reshape(n, n_bins)


def _split(maps: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    n = maps.shape[0]
    fail = maps[:, 1].reshape(n, -1) > 0
    die = fail | (maps[:, 0].reshape(n, -1) > 0)
    return fail, die


class RadialDensity:
    name = "radial"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        fail, die = _split(maps)
        r_hat = maps[:, 2].reshape(maps.shape[0], -1) / 255.0
        bins = np.minimum((r_hat * N_RADIAL).astype(np.int64), N_RADIAL - 1)
        density = _binned_density(bins, fail, die, N_RADIAL)
        out = pd.DataFrame(density, columns=[f"radial_{k}" for k in range(N_RADIAL)])
        outer = die & (r_hat > 0.85)
        out["edge_ratio"] = (fail & outer).sum(1) / np.maximum(fail.sum(1), 1)
        out["fail_ratio"] = fail.sum(1) / np.maximum(die.sum(1), 1)
        return out


class AngularDensity:
    name = "angular"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        fail, die = _split(maps)
        rows, cols = _grid()
        centre = (MAP_SIZE - 1) / 2
        _, theta = polar_coords(rows, cols, centre, centre)
        bins = np.broadcast_to(angular_bin(theta), fail.shape)
        density = _binned_density(bins, fail, die, N_ANGULAR)
        return pd.DataFrame(density, columns=[f"angular_{m}" for m in range(N_ANGULAR)])


class Lineness:
    """lambda_max / (lambda_1 + lambda_2) of failing-die (x, y): ~1 line, ~0.5 blob, 0 empty."""

    name = "lineness"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        fail, _ = _split(maps)
        rows, cols = _grid()
        weight = fail.astype(np.float64)
        count = np.maximum(weight.sum(1), 1)
        mx, my = weight @ cols / count, weight @ rows / count
        sxx = weight @ (cols * cols) / count - mx**2
        syy = weight @ (rows * rows) / count - my**2
        sxy = weight @ (cols * rows) / count - mx * my
        trace = sxx + syy
        root = np.sqrt((sxx - syy) ** 2 + 4 * sxy**2)
        value = np.divide(trace + root, 2 * trace, out=np.zeros_like(trace), where=trace > 1e-9)
        return pd.DataFrame({"lineness": value})


EXTRACTORS: list[FeatureExtractor] = [RadialDensity(), AngularDensity(), Lineness()]


def extract_features(maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
    parts = [extractor.extract(maps) for extractor in EXTRACTORS]
    return pd.concat(parts, axis=1).astype(np.float32)


def _extract_span(path: Path, span: tuple[int, int]) -> pd.DataFrame:
    maps = np.load(path, mmap_mode="r")
    return extract_features(np.asarray(maps[span[0] : span[1]]))


def extract_polar_parallel(
    memmap_path: Path, n: int, chunk: int = 256, workers: int | None = None
) -> pd.DataFrame:
    parts = map_spans(_extract_span, memmap_path, n, chunk, workers)
    return pd.concat(parts, ignore_index=True)


def build_polar_features(settings: Settings, workers: int | None = None) -> pd.DataFrame:
    out = settings.processed_dir
    index = pd.read_parquet(out / "wafer_maps_index.parquet", columns=["wafer_id"])
    features = extract_polar_parallel(out / "wafer_maps.npy", len(index), workers=workers)
    features.insert(0, "wafer_id", index["wafer_id"].to_numpy())
    features.to_parquet(out / "polar_features.parquet", index=False)
    return features
