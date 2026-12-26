"""Final vision metrics on the lot-disjoint test split and the zero-day hold-out, with figures."""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from waferguard.config import KNOWN_CLASSES, Settings
from waferguard.evaluation.metrics import NONE, classification_metrics
from waferguard.models.gradcam import class_activation_map, peak_coordinates
from waferguard.models.network import prepare_input
from waferguard.models.novelty import k_sigma_threshold, percentile_threshold
from waferguard.models.registry import LoadedModel, load_model
from waferguard.models.trainer import Predictions, Split, load_split, predict


def lot_flags(
    loaded: LoadedModel, split: Split, scores: np.ndarray, predicted: np.ndarray
) -> np.ndarray:
    """BH-FDR applied within each lot, exactly as at serving time."""
    flags = np.zeros(len(scores), dtype=bool)
    for rows in split.frame.groupby("lot_id").indices.values():
        flags[rows] = loaded.novelty.flag(scores[rows], predicted[rows])
    return flags


def localisation(loaded: LoadedModel, split: Split, n: int, seed: int) -> dict[str, float]:
    """Automated check (not hand-checked): is the CAM peak on / next to a failing die?"""
    labels = split.data.labels
    defects = np.flatnonzero(labels != NONE)
    pick = np.sort(np.random.default_rng(seed).choice(defects, min(n, len(defects)), False))
    maps, target = split.data.batch(pick)
    with torch.inference_mode():
        features, _ = loaded.model.encode(prepare_input(maps))
        cam = class_activation_map(loaded.model, features, target)
    peaks = peak_coordinates(cam, maps[:, 2] > 0)
    fail = maps[:, 1].float()[:, None]
    near = torch.nn.functional.max_pool2d(fail, 9, 1, 4)[:, 0] > 0
    on = np.mean([bool(fail[i, 0, r, c] > 0) for i, (r, c) in enumerate(peaks)])
    close = np.mean([bool(near[i, r, c]) for i, (r, c) in enumerate(peaks)])
    return {"checked": float(len(pick)), "peak_on_failing_die": float(on),
            "peak_within_4px": float(close)}  # fmt: skip


def figures(settings: Settings, loaded: LoadedModel, test: Split, pred: Predictions,
            probs: np.ndarray, metrics: dict[str, Any], known: np.ndarray,
            unseen: np.ndarray, mse_known: np.ndarray, mse_unseen: np.ndarray) -> None:  # fmt: skip
    out = settings.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(out / name, dpi=110)
        plt.close()

    matrix = np.array(metrics["confusion"], dtype=float)
    matrix /= np.maximum(matrix.sum(1, keepdims=True), 1)
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, cmap="Blues")
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            plt.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if matrix[i, j] > 0.5 else "black")  # fmt: skip
    plt.xticks(range(7), KNOWN_CLASSES, rotation=45)
    plt.yticks(range(7), KNOWN_CLASSES)
    plt.xlabel("predicted")
    plt.ylabel("true")
    save("confusion_matrix.png")

    plt.figure(figsize=(7, 5))
    for i, name in enumerate(KNOWN_CLASSES):
        precision, recall, _ = precision_recall_curve(test.data.labels == i, probs[:, i])
        plt.plot(recall, precision, label=name)
    plt.xlabel("recall")
    plt.ylabel("precision")
    plt.legend()
    save("pr_curves.png")

    plt.figure(figsize=(7, 4))
    bins = np.linspace(0, float(np.percentile(np.r_[mse_known, mse_unseen], 99)), 60).tolist()
    plt.hist(mse_known, bins, density=True, alpha=0.6, label="known (test)")
    plt.hist(mse_unseen, bins, density=True, alpha=0.6, label="zero-day")
    plt.xlabel("masked reconstruction MSE")
    plt.legend()
    save("mse_histograms.png")

    truth = np.r_[np.zeros(len(known)), np.ones(len(unseen))]
    fpr, tpr, _ = roc_curve(truth, np.r_[known, unseen])
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("false positive rate")
    plt.ylabel("true positive rate")
    save("zero_day_roc.png")

    rng = np.random.default_rng(settings.seed)
    picks: list[int] = []
    for i in range(len(KNOWN_CLASSES)):
        rows = np.flatnonzero(test.data.labels == i)
        picks += list(rng.choice(rows, min(2, len(rows)), False))
    maps, target = test.data.batch(np.array(picks))
    with torch.inference_mode():
        x = prepare_input(maps)
        result = loaded.model(x)
        cam = class_activation_map(loaded.model, result.features, target)
    die = (maps[:, 0] + 2 * maps[:, 1]).numpy()
    _, axes = plt.subplots(len(KNOWN_CLASSES), 4, figsize=(9, 2.2 * len(KNOWN_CLASSES)))
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= len(picks):
            continue
        ax.imshow(die[k], cmap="viridis", vmin=0, vmax=2)
        ax.imshow(cam[k], cmap="inferno", alpha=0.45)
        ax.set_title(KNOWN_CLASSES[int(target[k])], fontsize=9)
    save("gradcam_grid.png")

    _, axes = plt.subplots(2, min(6, (len(picks) + 1) // 2), figsize=(12, 4))
    for j in range(axes.shape[1]):
        k = j * 2
        axes[0, j].imshow(x[k, 1], cmap="magma", vmin=0, vmax=1)
        axes[1, j].imshow(result.recon[k, 1], cmap="magma", vmin=0, vmax=1)
        axes[0, j].set_title(KNOWN_CLASSES[int(target[k])], fontsize=9)
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    save("reconstructions.png")


def run_vision_eval(settings: Settings) -> dict[str, Any]:
    loaded = load_model(settings.artifacts_dir / "models")
    val, test, zero = (load_split(settings, s) for s in ("val", "test", "zero_day"))
    p_val, p_test, p_zero = (predict(loaded.model, s) for s in (val, test, zero))

    def scores(p: Predictions) -> np.ndarray:
        maha = loaded.novelty.mahalanobis(p.z.astype(np.float64))
        return loaded.novelty.combine(p.mse, maha)

    known, unseen = scores(p_test), scores(p_zero)
    logits = p_test.logits.copy()
    logits[:, NONE] += float(loaded.meta["none_bias"])
    pred = logits.argmax(1)
    truth = test.data.labels
    metrics = classification_metrics(truth, pred)
    zero_logits = p_zero.logits.copy()
    zero_logits[:, NONE] += float(loaded.meta["none_bias"])
    novel_test = lot_flags(loaded, test, known, pred)
    novel_zero = lot_flags(loaded, zero, unseen, zero_logits.argmax(1))
    is_none = truth == NONE
    metrics["false_alarm_rate_defect_or_novel"] = float(
        ((pred != NONE) | novel_test)[is_none].mean()
    )

    labels = np.r_[np.zeros(len(known)), np.ones(len(unseen))]
    maha_known = loaded.novelty.mahalanobis(p_test.z.astype(np.float64))
    maha_unseen = loaded.novelty.mahalanobis(p_zero.z.astype(np.float64))
    thresholds = {f"{k}-sigma": k_sigma_threshold(p_val.mse, k) for k in (2, 3, 4)}
    thresholds |= {f"p{p}": percentile_threshold(p_val.mse, p) for p in (98, 99, 99.5)}
    novelty = {
        "auroc_combined": float(roc_auc_score(labels, np.r_[known, unseen])),
        "auroc_mse": float(roc_auc_score(labels, np.r_[p_test.mse, p_zero.mse])),
        "auroc_mahalanobis": float(roc_auc_score(labels, np.r_[maha_known, maha_unseen])),
        "bh_detection_rate_zero_day": float(novel_zero.mean()),
        "bh_false_flag_rate_known": float(novel_test.mean()),
        "bh_empirical_fdr": float(novel_test.sum() / max(novel_test.sum() + novel_zero.sum(), 1)),
        "mse_thresholds": {
            name: {
                "threshold": value,
                "false_alarm_known": float((p_test.mse > value).mean()),
                "detection_zero_day": float((p_zero.mse > value).mean()),
            }
            for name, value in thresholds.items()
        },  # fmt: skip
    }
    report = {
        "model_version": loaded.version,
        "n_test": len(truth),
        "n_zero_day": len(unseen),
        "classification": metrics,
        "severity_mae_pts": float(np.abs(p_test.severity - test.severity).mean() * 100),
        "novelty": novelty,
        "gradcam": localisation(loaded, test, 100, settings.seed),
    }
    settings.reports_dir.mkdir(exist_ok=True)
    (settings.reports_dir / "vision_metrics.json").write_text(json.dumps(report, indent=2))
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    figures(settings, loaded, test, p_test, probs, metrics, known, unseen, p_test.mse, p_zero.mse)
    counts = pd.read_parquet(settings.processed_dir / "wafer_maps_index.parquet")
    table = counts.groupby(["failure_type", "split"], observed=True).size().unstack(fill_value=0)
    (settings.reports_dir / "class_counts.txt").write_text(table.to_string())
    return report
