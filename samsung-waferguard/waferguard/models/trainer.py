"""Joint training: L = FocalLoss + lambda_r * masked MSE + lambda_s * Huber(severity)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import structlog
import torch
import yaml
from pydantic import BaseModel, ConfigDict
from torch.nn import functional as F

from waferguard.config import KNOWN_CLASSES, Settings
from waferguard.evaluation.metrics import classification_metrics, tune_none_bias
from waferguard.features.telemetry import SUMMARY_COLUMNS
from waferguard.models.dataset import MemmapWaferDataset, augment, sensor_matrix
from waferguard.models.losses import (
    FocalLoss,
    inverse_sqrt_alpha,
    masked_recon_error,
    masked_recon_mse,
)
from waferguard.models.network import WaferNetHybrid, prepare_input
from waferguard.models.novelty import NoveltyModel, percentile_threshold
from waferguard.models.registry import save_model

log = structlog.get_logger("waferguard")


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = 12
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 0.01
    gamma: float = 2.0
    lambda_recon: float = 1.0
    lambda_severity: float = 5.0
    attention: bool = True
    augment: bool = True
    samples_per_epoch: int = 24000
    sampler_power: float = 0.4
    width: int = 32
    patience: int = 4
    init_from: str = ""  # weights to warm-start from, relative to artifacts/ (after a crash)
    train_fraction: float = 1.0
    val_none_cap: int = 4000  # 'none' wafers scored per epoch (re-weighted); 0 = all

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(slots=True)
class Split:
    data: MemmapWaferDataset
    sensors: npt.NDArray[np.float32]
    severity: npt.NDArray[np.float32]
    frame: pd.DataFrame


def take(split: Split, rows: npt.NDArray[np.int64]) -> Split:
    frame = split.frame.iloc[rows].reset_index(drop=True)
    return Split(MemmapWaferDataset(split.data.memmap_path, frame), split.sensors[rows],
                 split.severity[rows], frame)  # fmt: skip


def cap_none(split: Split, cap: int, seed: int) -> tuple[Split, npt.NDArray[np.float64]]:
    """All defect wafers plus at most ``cap`` normal ones, weighted back to the true mix."""
    labels = split.data.labels
    none = np.flatnonzero(labels == KNOWN_CLASSES.index("none"))
    if cap <= 0 or len(none) <= cap:
        return split, np.ones(len(labels))
    keep = np.random.default_rng(seed).choice(none, cap, replace=False)
    rows = np.sort(np.r_[np.flatnonzero(labels != KNOWN_CLASSES.index("none")), keep])
    weight = np.where(labels[rows] == KNOWN_CLASSES.index("none"), len(none) / cap, 1.0)
    return take(split, rows), weight


@dataclass(slots=True)
class Predictions:
    logits: npt.NDArray[np.float32]
    mse: npt.NDArray[np.float64]
    z: npt.NDArray[np.float32]
    severity: npt.NDArray[np.float32]


def load_split(settings: Settings, name: str) -> Split:
    out = settings.processed_dir
    index = pd.read_parquet(out / "wafer_maps_index.parquet")
    summary = pd.read_parquet(out / "lot_sensor_summary.parquet")
    summary = summary.assign(lot_id=summary["lot_id"].astype(str)).set_index("lot_id")
    frame = index[index["split"] == name].reset_index(drop=True)
    sensors = sensor_matrix(summary.reindex(frame["lot_id"]), SUMMARY_COLUMNS)
    return Split(
        MemmapWaferDataset(out / "wafer_maps.npy", frame),
        sensors,
        frame["fail_ratio"].to_numpy(np.float32),
        frame,
    )


@torch.inference_mode()
def predict(model: WaferNetHybrid, split: Split, batch_size: int = 128) -> Predictions:
    model.eval()
    logits, errors, latents, severity = [], [], [], []
    for start in range(0, len(split.data), batch_size):
        items = np.arange(start, min(start + batch_size, len(split.data)))
        maps, _ = split.data.batch(items)
        x = prepare_input(maps).contiguous(memory_format=torch.channels_last)
        out = model(x, torch.from_numpy(split.sensors[items]))
        logits.append(out.logits.numpy())
        errors.append(masked_recon_error(out.recon, x).numpy())
        latents.append(out.z.numpy())
        severity.append(out.severity.numpy())
    return Predictions(
        np.concatenate(logits),
        np.concatenate(errors).astype(np.float64),
        np.concatenate(latents),
        np.concatenate(severity),
    )


def sample_epoch(
    labels: npt.NDArray[np.integer[Any]], n: int, power: float, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    """Class-balanced sampling with replacement, weight = 1 / count**power."""
    counts = np.bincount(labels, minlength=len(KNOWN_CLASSES))
    weights = 1.0 / np.maximum(counts, 1)[labels] ** power
    return rng.choice(len(labels), size=n, replace=True, p=weights / weights.sum())


def train(
    settings: Settings, config: TrainConfig, verbose: bool = True
) -> tuple[WaferNetHybrid, list[dict[str, float]], Split, Split]:
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    generator = torch.Generator().manual_seed(settings.seed)
    train_split, val_split = load_split(settings, "train"), load_split(settings, "val")
    pool = np.arange(len(train_split.data))
    if config.train_fraction < 1:
        pool = rng.choice(pool, size=int(len(pool) * config.train_fraction), replace=False)
    labels = train_split.data.labels

    torch.set_flush_denormal(True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = WaferNetHybrid(attention=config.attention, width=config.width)
    if config.init_from:
        weights = settings.artifacts_dir / config.init_from
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(memory_format=torch.channels_last)
    counts = torch.tensor(np.bincount(labels[pool], minlength=len(KNOWN_CLASSES)))
    focal = FocalLoss(config.gamma, inverse_sqrt_alpha(counts))
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)  # fmt: skip
    samples = min(config.samples_per_epoch, len(pool) * 4)
    steps = samples // config.batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=config.lr, total_steps=max(steps * config.epochs, 2), pct_start=0.15
    )
    scored, weight = cap_none(val_split, config.val_none_cap, settings.seed)
    checkpoint = settings.artifacts_dir / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        model.train()
        order = pool[sample_epoch(labels[pool], steps * config.batch_size,
                                  config.sampler_power, rng)]  # fmt: skip
        total = 0.0
        for step in range(steps):
            items = np.sort(order[step * config.batch_size : (step + 1) * config.batch_size])
            maps, target = train_split.data.batch(items)
            x = prepare_input(maps)
            if config.augment:
                x = augment(x, generator)
            x = x.contiguous(memory_format=torch.channels_last)
            out = model(x, torch.from_numpy(train_split.sensors[items]))
            severity = torch.from_numpy(train_split.severity[items])
            loss = (
                focal(out.logits, target)
                + config.lambda_recon * masked_recon_mse(out.recon, x)
                + config.lambda_severity * F.huber_loss(out.severity, severity, delta=0.1)
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            schedule.step()
            total += float(loss.detach())
        val = predict(model, scored)
        metrics = classification_metrics(scored.data.labels, val.logits.argmax(1), weight)
        record = {
            "epoch": float(epoch),
            "train_loss": total / max(steps, 1),
            "val_macro_f1": metrics["macro_f1"],
            "val_cwr": metrics["cwr"],
            "val_false_alarm": metrics["false_alarm_rate"],
            "val_mse": float(val.mse.mean()),
            "seconds": time.perf_counter() - start,
        }
        history.append(record)
        if verbose:
            log.info("epoch", **{k: round(v, 4) for k, v in record.items()})
        if metrics["macro_f1"] > best_f1:
            best_f1, stale = metrics["macro_f1"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, checkpoint)
        else:
            stale += 1
            if stale >= config.patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, history, train_split, val_split


def calibrate(
    model: WaferNetHybrid,
    train_split: Split,
    val_split: Split,
    seed: int,
    weight: npt.NDArray[np.float64] | None = None,
    reference_size: int = 8000,
) -> tuple[float, NoveltyModel, Predictions]:
    """Fit the decision offset and the novelty model on known-class data only."""
    val = predict(model, val_split)
    bias = tune_none_bias(val.logits, val_split.data.labels, weight=weight)
    rng = np.random.default_rng(seed)
    size = min(reference_size, len(train_split.data))
    pick = np.sort(rng.choice(len(train_split.data), size, replace=False))
    train_z = predict(model, take(train_split, pick)).z.astype(np.float64)
    novelty = NoveltyModel.fit(train_z, val.z.astype(np.float64), val.mse)
    adjusted = val.logits.copy()
    adjusted[:, KNOWN_CLASSES.index("none")] += bias
    scores = novelty.combine(val.mse, novelty.mahalanobis(val.z.astype(np.float64)))
    novelty.calibrate_classes(scores, adjusted.argmax(1))
    return bias, novelty, val


def train_and_register(settings: Settings, config: TrainConfig) -> dict[str, Any]:
    model, history, train_split, val_split = train(settings, config)
    bias, novelty, val = calibrate(model, train_split, val_split, settings.seed)
    adjusted = val.logits.copy()
    adjusted[:, KNOWN_CLASSES.index("none")] += bias
    metrics = classification_metrics(val_split.data.labels, adjusted.argmax(1))
    meta = {
        **config.model_dump(),
        "none_bias": bias,
        "seed": settings.seed,
        "val_macro_f1": metrics["macro_f1"],
        "history": history,
    }
    version = save_model(settings.artifacts_dir / "models", model, novelty, meta)
    thresholds = {
        "model_version": version,
        "none_logit_bias": bias,
        "novelty_fdr_q": 0.05,
        "recon_mse": {f"p{p}": percentile_threshold(val.mse, p) for p in (98, 99, 99.5)},
    }
    target = settings.artifacts_dir / "thresholds"
    target.mkdir(parents=True, exist_ok=True)
    (target / "thresholds.yaml").write_text(yaml.safe_dump(thresholds), encoding="utf-8")
    (settings.reports_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    return {"version": version, "val": {k: metrics[k] for k in
            ("macro_f1", "cwr", "false_alarm_rate", "recall")}}  # fmt: skip
