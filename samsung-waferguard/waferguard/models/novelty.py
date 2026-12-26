"""Novelty scoring: masked reconstruction error + Mahalanobis distance, with BH-FDR control."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

Float = npt.NDArray[np.float64]
Labels = npt.NDArray[np.int64]
MIN_CLASS_REFERENCE = 50


def benjamini_hochberg(p_values: npt.ArrayLike, q: float = 0.05) -> npt.NDArray[np.bool_]:
    p = np.asarray(p_values, dtype=np.float64)
    reject = np.zeros(p.shape, dtype=bool)
    if p.size == 0:
        return reject
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, p.size + 1) / p.size
    if passed.any():
        reject[order[: np.flatnonzero(passed).max() + 1]] = True
    return reject


def k_sigma_threshold(errors: npt.ArrayLike, k: float) -> float:
    e = np.asarray(errors, dtype=np.float64)
    return float(e.mean() + k * e.std())


def percentile_threshold(errors: npt.ArrayLike, percentile: float) -> float:
    return float(np.percentile(np.asarray(errors, dtype=np.float64), percentile))


def _ecdf(reference_sorted: Float, values: Float) -> Float:
    return np.searchsorted(reference_sorted, values, side="right") / len(reference_sorted)


@dataclass(slots=True)
class NoveltyModel:
    mean: Float
    precision: Float
    ref_mse: Float  # sorted, validation known-class wafers
    ref_maha: Float  # sorted
    ref_score: Float  # sorted combined scores
    class_scores: dict[int, Float] | None = None  # sorted, keyed by predicted class

    @classmethod
    def fit(cls, train_z: Float, val_z: Float, val_mse: Float, lam: float = 1e-3) -> NoveltyModel:
        mean = train_z.mean(axis=0)
        centred = train_z - mean
        cov = centred.T @ centred / max(len(train_z) - 1, 1)
        precision = np.linalg.inv(cov + lam * np.eye(cov.shape[0]))
        partial = cls(mean, precision, np.sort(val_mse), np.empty(0), np.empty(0))
        maha = partial.mahalanobis(val_z)
        partial.ref_maha = np.sort(maha)
        partial.ref_score = np.sort(partial.combine(val_mse, maha))
        return partial

    def mahalanobis(self, z: Float) -> Float:
        d = np.asarray(z, dtype=np.float64) - self.mean
        out: Float = np.einsum("ij,jk,ik->i", d, self.precision, d)
        return out

    def combine(self, mse: Float, maha: Float) -> Float:
        return (_ecdf(self.ref_mse, mse) + _ecdf(self.ref_maha, maha)) / 2

    def calibrate_classes(self, scores: Float, predicted: Labels) -> None:
        """Per-predicted-class reference, so dense defects are not compared with clean wafers."""
        self.class_scores = {
            int(k): np.sort(scores[predicted == k])
            for k in np.unique(predicted)
            if (predicted == k).sum() >= MIN_CLASS_REFERENCE
        }

    def p_values(self, scores: Float, predicted: Labels | None = None) -> Float:
        """Conformal p-values; classes without their own reference use the pooled one."""
        out = self._p_against(self.ref_score, scores)
        if predicted is not None and self.class_scores:
            for k, reference in self.class_scores.items():
                rows = predicted == k
                out[rows] = self._p_against(reference, scores[rows])
        return out

    @staticmethod
    def _p_against(reference: Float, scores: Float) -> Float:
        below = np.searchsorted(reference, scores, side="left")
        out: Float = (len(reference) - below + 1) / (len(reference) + 1)
        return out

    def flag(
        self, scores: Float, predicted: Labels | None = None, q: float = 0.05
    ) -> npt.NDArray[np.bool_]:
        """Call once per lot: BH controls the false discovery rate across its wafers."""
        return benjamini_hochberg(self.p_values(scores, predicted), q)

    def save(self, path: Path) -> None:
        arrays = {"mean": self.mean, "precision": self.precision, "ref_mse": self.ref_mse,
                  "ref_maha": self.ref_maha, "ref_score": self.ref_score}  # fmt: skip
        arrays |= {f"class_{k}": v for k, v in (self.class_scores or {}).items()}
        np.savez(path, **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Path) -> NoveltyModel:
        with np.load(path) as data:
            classes = {int(k[6:]): data[k] for k in data.files if k.startswith("class_")}
            return cls(data["mean"], data["precision"], data["ref_mse"], data["ref_maha"],
                       data["ref_score"], classes or None)  # fmt: skip
