"""Scoring service used by the agent, the API and the evaluation code."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from waferguard.config import KNOWN_CLASSES, Settings
from waferguard.core.decorators import timed
from waferguard.domain.schemas import AnalyzeOutput, Novelty, VisionSignature
from waferguard.features.polar import extract_features
from waferguard.features.telemetry import SUMMARY_COLUMNS
from waferguard.models.dataset import sensor_matrix
from waferguard.models.gradcam import class_activation_map, peak_coordinates
from waferguard.models.network import prepare_input
from waferguard.models.registry import LoadedModel, load_model

NONE = KNOWN_CLASSES.index("none")


class VisionService:
    def __init__(self, settings: Settings, loaded: LoadedModel | None = None) -> None:
        out = settings.processed_dir
        self.loaded = loaded or load_model(settings.artifacts_dir / "models")
        self.index = pd.read_parquet(out / "wafer_maps_index.parquet").set_index("wafer_id")
        self.maps = np.load(out / "wafer_maps.npy", mmap_mode="r")
        summary = pd.read_parquet(out / "lot_sensor_summary.parquet")
        self.sensors = dict(
            zip(
                summary["lot_id"].astype(str), sensor_matrix(summary, SUMMARY_COLUMNS), strict=True
            )  # fmt: skip
        )

    def wafer_map(self, wafer_id: str) -> npt.NDArray[np.uint8]:
        row = int(self.index.loc[[wafer_id], "row"].to_numpy()[0])
        out: npt.NDArray[np.uint8] = np.array(self.maps[row])
        return out

    def lot_wafers(self, lot_id: str) -> list[str]:
        return sorted(self.index.index[self.index["lot_id"] == lot_id])

    def _forward(
        self, maps: npt.NDArray[np.uint8], sensors: npt.NDArray[np.float32]
    ) -> tuple[torch.Tensor, ...]:
        model = self.loaded.model
        with torch.inference_mode():
            x = prepare_input(torch.from_numpy(maps)).contiguous(memory_format=torch.channels_last)
            out = model(x, torch.from_numpy(sensors))
            target = x[:, :2]
            inside = (target.sum(1, keepdim=True) > 0).float()
            mse = ((out.recon - target) ** 2 * inside).sum((1, 2, 3)) / (
                inside.sum((1, 2, 3)) * 2
            ).clamp(min=1)
            logits = out.logits.clone()
            logits[:, NONE] += float(self.loaded.meta.get("none_bias", 0.0))
        return logits, mse, out.z, out.features, out.severity

    def analyze(
        self,
        maps: npt.NDArray[np.uint8],
        sensors: npt.NDArray[np.float32] | None = None,
        wafer_ids: list[str] | None = None,
        return_gradcam: bool = True,
    ) -> list[VisionSignature]:
        """Score one lot's wafers ``[n, 3, 64, 64]``."""
        n = len(maps)
        if sensors is None:
            sensors = np.zeros((n, self.loaded.model.sensor_dim), dtype=np.float32)
        logits, mse, z, features, severity = self._forward(maps, sensors)
        probs = torch.softmax(logits, dim=1)
        maha = self.loaded.novelty.mahalanobis(z.numpy().astype(np.float64))
        errors = mse.numpy().astype(np.float64)
        scores = self.loaded.novelty.combine(errors, maha)
        flags = self.loaded.novelty.flag(scores, logits.argmax(1).numpy())
        frame = extract_features(maps)
        columns = {str(name): frame[name].to_numpy() for name in frame.columns}
        peaks = [(0, 0)] * n
        if return_gradcam:
            with torch.inference_mode():
                cams = class_activation_map(self.loaded.model, features, probs.argmax(1))
                peaks = peak_coordinates(cams, torch.from_numpy(maps[:, 2] > 0))
        results = []
        for i in range(n):
            results.append(
                VisionSignature(
                    wafer_id=wafer_ids[i] if wafer_ids else "",
                    class_probs={
                        c: round(float(p), 4) for c, p in zip(KNOWN_CLASSES, probs[i], strict=True)
                    },  # fmt: skip
                    novelty=Novelty(
                        recon_mse=float(errors[i]),
                        mahalanobis=float(maha[i]),
                        score=float(scores[i]),
                        is_novel=bool(flags[i]),
                    ),  # fmt: skip
                    radial_profile=[
                        round(float(columns[f"radial_{k}"][i]), 4) for k in range(10)
                    ],  # fmt: skip
                    edge_ratio=float(columns["edge_ratio"][i]),
                    lineness=float(columns["lineness"][i]),
                    gradcam_peak=peaks[i],
                    severity_yield_loss_pct=round(float(severity[i]) * 100, 2),
                )
            )
        return results

    def heatmap(self, wafer_id: str) -> npt.NDArray[np.float32]:
        maps = self.wafer_map(wafer_id)[None]
        zeros = np.zeros((1, self.loaded.model.sensor_dim), dtype=np.float32)
        logits, _, _, features, _ = self._forward(maps, zeros)
        with torch.inference_mode():
            cam = class_activation_map(self.loaded.model, features, logits.argmax(1))
        out: npt.NDArray[np.float32] = cam[0].numpy()
        return out

    @timed(30 * 25)
    def analyze_ids(self, wafer_ids: list[str], return_gradcam: bool = True) -> AnalyzeOutput:
        unknown = [w for w in wafer_ids if w not in self.index.index]
        if unknown:
            raise KeyError(f"unknown wafer_ids: {unknown[:3]}")
        rows = self.index.loc[wafer_ids]
        maps = np.array(self.maps[rows["row"].to_numpy()])
        zero = np.zeros(self.loaded.model.sensor_dim, dtype=np.float32)
        sensors = np.stack([self.sensors.get(lot, zero) for lot in rows["lot_id"]])
        results = self.analyze(maps, sensors, wafer_ids, return_gradcam)
        return AnalyzeOutput(
            results=results, model_version=f"wafernet-hybrid-{self.loaded.version}"
        )
