"""A small synthetic fab, built once per session through the real pipeline code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waferguard.config import KNOWN_CLASSES, Settings
from waferguard.data.fab_context import ContextConfig, build_fab_context
from waferguard.data.sop_corpus import ensure_corpus
from waferguard.data.wafer_maps import build_wafer_maps
from waferguard.domain.schemas import AnalyzeOutput, Novelty, VisionSignature
from waferguard.features.polar import build_polar_features, extract_features
from waferguard.features.telemetry import build_telemetry_features


def make_map(pattern: str, rng: np.random.Generator, size: int = 40) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    r = np.hypot(xx - c, yy - c) / c
    die = r <= 1
    fail = rng.random(die.shape) < 0.01
    if pattern == "Center":
        fail |= (r < 0.3) & (rng.random(die.shape) < 0.85)
    elif pattern == "Donut":
        fail |= (r > 0.4) & (r < 0.65) & (rng.random(die.shape) < 0.85)
    elif pattern == "Edge-Ring":
        fail |= (r > 0.85) & (rng.random(die.shape) < 0.85)
    elif pattern == "Edge-Loc":
        fail |= (r > 0.8) & (np.arctan2(c - yy, xx - c) > 2.2)
    elif pattern == "Loc":
        fail |= np.hypot(xx - c - 7, yy - c - 4) < 5
    elif pattern == "Scratch":
        fail |= (np.abs(yy - 0.5 * xx - 8) < 1) & (r < 0.9)
    elif pattern == "Near-full":
        fail |= rng.random(die.shape) < 0.95
    elif pattern == "Random":
        fail |= rng.random(die.shape) < 0.4
    return np.where(die, np.where(fail, 2, 1), 0).astype(np.uint8)


def make_frame(lots: int = 200, wafers: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patterns = [*KNOWN_CLASSES, "Near-full", "Random"]
    rows = []
    for lot in range(lots):
        main = patterns[lot % len(patterns)] if lot % 2 == 0 else "none"
        for w in range(1, wafers + 1):
            label = main if w <= wafers - 2 else "none"
            rows.append({"waferMap": make_map(label, rng), "lotName": f"lot{lot + 1}",
                         "waferIndex": float(w), "dieSize": 1200.0 + lot,
                         "failureType": np.array([[label]])})  # fmt: skip
    return pd.DataFrame(rows)


def make_secom(rows: int = 600, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((rows, 20)).astype(np.float32)
    values[rng.random(values.shape) < 0.01] = np.nan
    return pd.DataFrame(values, columns=[f"s{i:03d}" for i in range(20)])


class FakeVision:
    """Perfect classifier that reads the labels, so agent tests do not depend on training."""

    def __init__(self, settings: Settings) -> None:
        out = settings.processed_dir
        self.index = pd.read_parquet(out / "wafer_maps_index.parquet").set_index("wafer_id")
        self.maps = np.load(out / "wafer_maps.npy", mmap_mode="r")

    def lot_wafers(self, lot_id: str) -> list[str]:
        return sorted(self.index.index[self.index["lot_id"] == lot_id])

    def wafer_map(self, wafer_id: str) -> np.ndarray:
        return np.array(self.maps[int(self.index.at[wafer_id, "row"])])

    def heatmap(self, wafer_id: str) -> np.ndarray:
        return np.zeros((64, 64), dtype=np.float32) + self.wafer_map(wafer_id)[1]

    def analyze_ids(self, wafer_ids: list[str], return_gradcam: bool = True) -> AnalyzeOutput:
        results = []
        for wafer_id in wafer_ids:
            label = str(self.index.at[wafer_id, "failure_type"])
            novel = label not in KNOWN_CLASSES
            polar = extract_features(self.wafer_map(wafer_id)[None]).iloc[0]
            probs = {c: (0.94 if c == label else 0.01) for c in KNOWN_CLASSES}
            results.append(VisionSignature(
                wafer_id=wafer_id, class_probs=probs,
                novelty=Novelty(recon_mse=0.01, mahalanobis=1.0, score=0.99 if novel else 0.1,
                                is_novel=novel),
                radial_profile=[float(polar[f"radial_{k}"]) for k in range(10)],
                edge_ratio=float(polar["edge_ratio"]), lineness=float(polar["lineness"]),
                gradcam_peak=(1, 1), severity_yield_loss_pct=10.0,
            ))  # fmt: skip
        return AnalyzeOutput(results=results, model_version="fake")


def build_mini_fab(root: Path) -> Settings:
    settings = Settings(root=root, approval_secret="test-secret", llm_provider="rule")
    settings.reports_dir.mkdir(parents=True)
    build_wafer_maps(make_frame(), settings)
    ensure_corpus(settings.sop_path)
    build_fab_context(settings, make_secom(), ContextConfig(calendar_days=8, event_size=5))
    build_polar_features(settings, workers=1)
    build_telemetry_features(settings)
    return settings


@pytest.fixture(scope="session")
def fab(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return build_mini_fab(tmp_path_factory.mktemp("fab"))
