from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def coverage_at(y_proba_max: np.ndarray, threshold: float) -> float:
    values = np.asarray(y_proba_max, dtype=float)
    if values.size == 0:
        return 0.0
    return float((values >= threshold).mean())


def precision_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba_max: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[tuple[float, float, float]]:
    if thresholds is None:
        thresholds = np.arange(0.0, 1.01, 0.05)

    curve = []
    for t in thresholds:
        mask = y_proba_max >= t
        coverage = mask.mean()
        precision = (y_pred[mask] == y_true[mask]).mean() if coverage > 0 else 1.0
        curve.append((float(t), float(precision), float(coverage)))

    return curve


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


def _binned(confidence: Sequence[float], correct: Sequence[bool], bins: int):
    values = np.asarray(confidence, dtype=float)
    hits = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (values >= lower) & (values <= upper)
        else:
            mask = (values >= lower) & (values < upper)
        yield lower, upper, values[mask], hits[mask]


def reliability_bins(
    confidence: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> list[ReliabilityBin]:
    out = []
    for lower, upper, values, hits in _binned(confidence, correct, bins):
        count = int(values.size)
        out.append(
            ReliabilityBin(
                lower=lower,
                upper=upper,
                count=count,
                mean_confidence=float(values.mean()) if count else 0.0,
                accuracy=float(hits.mean()) if count else 0.0,
            )
        )
    return out


def brier_score(confidence: Sequence[float], correct: Sequence[bool]) -> float:
    values = np.asarray(confidence, dtype=float)
    if values.size == 0:
        return 0.0
    hits = np.asarray(correct, dtype=float)
    return float(((values - hits) ** 2).mean())


def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> float:
    values = np.asarray(confidence, dtype=float)
    total = values.size
    if total == 0:
        return 0.0
    error = 0.0
    for bin_ in reliability_bins(values, correct, bins=bins):
        if bin_.count:
            error += (bin_.count / total) * abs(bin_.accuracy - bin_.mean_confidence)
    return float(error)


__all__ = [
    "ReliabilityBin",
    "brier_score",
    "coverage_at",
    "expected_calibration_error",
    "precision_coverage_curve",
    "reliability_bins",
]
