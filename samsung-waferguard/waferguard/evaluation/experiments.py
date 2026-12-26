"""Ablation table (short, reduced-data runs, comparable with each other) and the baseline."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from waferguard.config import KNOWN_CLASSES, Settings
from waferguard.evaluation.metrics import classification_metrics
from waferguard.models.dataset import LABEL_INDEX
from waferguard.models.trainer import (
    TrainConfig,
    calibrate,
    cap_none,
    load_split,
    predict,
    train,
)

BASE = TrainConfig(epochs=2, samples_per_epoch=3840, train_fraction=0.35, patience=2,
                   val_none_cap=2000)  # fmt: skip
RUNS: dict[str, dict[str, Any]] = {
    "gamma0": {"gamma": 0.0},
    "gamma1": {"gamma": 1.0},
    "gamma2 (base)": {},
    "gamma3": {"gamma": 3.0},
    "no_attention": {"attention": False},
    "base_batch64": {"batch_size": 64},
    "no_augment": {"batch_size": 64, "augment": False},
    "lambda_r=0": {"batch_size": 64, "lambda_recon": 0.0},
    "lambda_r=0.25": {"batch_size": 64, "lambda_recon": 0.25},
    "lambda_r=4": {"batch_size": 64, "lambda_recon": 4.0},
    "natural_sampling": {"batch_size": 64, "sampler_power": 0.0},
    "balanced_sampling": {"batch_size": 64, "sampler_power": 1.0},
    "no_severity": {"batch_size": 64, "lambda_severity": 0.0},
    "width16": {"batch_size": 64, "width": 16},
}


def run_baseline(settings: Settings) -> dict[str, Any]:
    """Gradient boosting on polar features only."""
    features = pd.read_parquet(settings.processed_dir / "polar_features.parquet")
    index = pd.read_parquet(settings.processed_dir / "wafer_maps_index.parquet")
    data = features.merge(index[["wafer_id", "split", "failure_type"]], on="wafer_id")
    columns = [c for c in features.columns if c != "wafer_id"]
    part = {s: data[data["split"] == s] for s in ("train", "val")}
    truth = {s: p["failure_type"].astype(str).map(LABEL_INDEX).to_numpy() for s, p in part.items()}
    model = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=63,
                           class_weight="balanced", random_state=settings.seed, n_jobs=4,
                           verbose=-1)  # fmt: skip
    model.fit(part["train"][columns], truth["train"])
    pred = np.asarray(model.predict(part["val"][columns]), dtype=np.int64)
    return classification_metrics(truth["val"], pred)


def summarise(name: str, metrics: dict[str, Any], auroc: float | None) -> dict[str, Any]:
    row = {"run": name, "macro_f1": metrics["macro_f1"], "cwr": metrics["cwr"],
           "false_alarm": metrics["false_alarm_rate"], "zero_day_auroc": auroc}  # fmt: skip
    return row | {f"recall_{c}": metrics["recall"][c] for c in KNOWN_CLASSES}


def run_experiments(settings: Settings) -> str:
    target = settings.reports_dir / "experiments.json"
    rows: list[dict[str, Any]] = json.loads(target.read_text()) if target.exists() else []
    done = {row["run"] for row in rows}
    zero = load_split(settings, "zero_day")

    def store(row: dict[str, Any]) -> None:
        rows.append(row)
        target.write_text(json.dumps(rows, indent=2))
        print(row["run"], round(row["macro_f1"], 4), row["zero_day_auroc"], flush=True)

    if "baseline_lightgbm_polar" not in done:
        store(summarise("baseline_lightgbm_polar", run_baseline(settings), None))
    for name, change in RUNS.items():
        if name in done:
            continue
        config = BASE.model_copy(update=change)
        model, _, train_split, val_split = train(settings, config, verbose=False)
        scored, weight = cap_none(val_split, config.val_none_cap, settings.seed)
        _, novelty, val = calibrate(model, train_split, scored, settings.seed, weight, 4000)
        unseen = predict(model, zero)
        known = novelty.combine(val.mse, novelty.mahalanobis(val.z.astype("float64")))
        new = novelty.combine(unseen.mse, novelty.mahalanobis(unseen.z.astype("float64")))
        auroc = float(roc_auc_score([0] * len(known) + [1] * len(new), [*known, *new]))
        metrics = classification_metrics(scored.data.labels, val.logits.argmax(1), weight)
        row = summarise(name, metrics, auroc)
        store(row | {"batch_size": config.batch_size})
    table = pd.DataFrame(rows)
    networks = table["run"] != "baseline_lightgbm_polar"
    table.loc[networks, "batch_size"] = table.loc[networks, "batch_size"].fillna(128)
    table = table.round(4).astype(object).where(table.notna(), "-")
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in table.to_numpy())
    note = (
        "All network runs use 35% of the training pool, 3,840 samples/epoch and 2 epochs (CPU "
        "budget), so they are only a coarse comparison between settings, not the final model's "
        "numbers. Differences of a few points are within noise. Metrics are on the validation "
        "split ('none' subsampled and re-weighted). Runs with batch_size 128 compare against "
        "'gamma2 (base)'; runs with batch_size 64 (changed midway because the 4 GB machine ran "
        "out of memory) compare against 'base_batch64'.\n\n"
    )
    (settings.reports_dir / "experiments.md").write_text(
        "# Experiment table\n\n" + note + header + body, encoding="utf-8"
    )
    return f"{len(rows)} runs written to reports/experiments.md"
