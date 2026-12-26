"""Versioned model directory: ``artifacts/models/v{n}`` plus a PROMOTED pointer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyModel


@dataclass(slots=True)
class LoadedModel:
    model: WaferNetHybrid
    novelty: NoveltyModel
    meta: dict[str, Any]
    version: str


def next_version(models_dir: Path) -> str:
    numbers = [int(p.name[1:]) for p in models_dir.glob("v*") if p.name[1:].isdigit()]
    return f"v{max(numbers, default=0) + 1}"


def save_model(
    models_dir: Path,
    model: WaferNetHybrid,
    novelty: NoveltyModel,
    meta: dict[str, Any],
    promote: bool = True,
) -> str:
    version = next_version(models_dir)
    target = models_dir / version
    target.mkdir(parents=True)
    torch.save(model.state_dict(), target / "model.pt")
    novelty.save(target / "novelty.npz")
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if promote:
        (models_dir / "PROMOTED").write_text(version, encoding="utf-8")
    return version


def load_model(models_dir: Path, version: str | None = None) -> LoadedModel:
    if version is None:
        pointer = models_dir / "PROMOTED"
        if not pointer.exists():
            raise FileNotFoundError(f"no promoted model in {models_dir}; run `train` first")
        version = pointer.read_text(encoding="utf-8").strip()
    source = models_dir / version
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    model = WaferNetHybrid(attention=meta.get("attention", True), width=meta.get("width", 32))
    model.load_state_dict(torch.load(source / "model.pt", map_location="cpu", weights_only=True))
    model.to(memory_format=torch.channels_last)
    model.eval()
    return LoadedModel(model, NoveltyModel.load(source / "novelty.npz"), meta, version)
