"""Classification metrics shared by training and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import confusion_matrix

from waferguard.config import KNOWN_CLASSES
from waferguard.data.sop_corpus import SCRAP_COST_WEIGHTS

Int = npt.NDArray[np.integer[Any]]
NONE = KNOWN_CLASSES.index("none")


def classification_metrics(
    truth: Int, pred: Int, weight: npt.NDArray[np.float64] | None = None
) -> dict[str, Any]:
    """``weight`` restores true class proportions when a class was subsampled."""
    matrix = confusion_matrix(
        truth, pred, labels=list(range(len(KNOWN_CLASSES))), sample_weight=weight
    )
    support, predicted, correct = matrix.sum(1), matrix.sum(0), np.diag(matrix)
    recall = correct / np.maximum(support, 1)
    precision = correct / np.maximum(predicted, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    present = support > 0
    weights = np.array([SCRAP_COST_WEIGHTS[c] for c in KNOWN_CLASSES], dtype=float)
    false_alarm = 1 - recall[NONE] if support[NONE] else 0.0
    return {
        "macro_f1": float(f1[present].mean()),
        "cwr": float((weights * recall)[present].sum() / weights[present].sum()),
        "recall": {c: float(recall[i]) for i, c in enumerate(KNOWN_CLASSES)},
        "precision": {c: float(precision[i]) for i, c in enumerate(KNOWN_CLASSES)},
        "f1": {c: float(f1[i]) for i, c in enumerate(KNOWN_CLASSES)},
        "support": {c: int(support[i]) for i, c in enumerate(KNOWN_CLASSES)},
        "false_alarm_rate": float(false_alarm),
        "confusion": matrix.tolist(),
    }


def tune_none_bias(
    logits: npt.NDArray[np.float32],
    truth: Int,
    max_false_alarm: float = 0.02,
    weight: npt.NDArray[np.float64] | None = None,
) -> float:
    """Offset added to the 'none' logit: best validation macro-F1 within the false-alarm budget."""
    best_bias, best_f1, fallback, fallback_rate = None, -1.0, 0.0, 1.0
    for bias in np.arange(-2.0, 6.01, 0.25):
        adjusted = logits.copy()
        adjusted[:, NONE] += bias
        metrics = classification_metrics(truth, adjusted.argmax(1), weight)
        rate = metrics["false_alarm_rate"]
        if rate < fallback_rate:
            fallback, fallback_rate = float(bias), rate
        if rate <= max_false_alarm and metrics["macro_f1"] > best_f1:
            best_bias, best_f1 = float(bias), metrics["macro_f1"]
    return fallback if best_bias is None else best_bias
