from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from einvoice.evaluation import (
    ReliabilityBin,
    brier_score,
    coverage_at,
    expected_calibration_error,
    precision_coverage_curve,
    reliability_bins,
)

DECLINED = "\x00declined"

_DECLINED_CONFIDENCE = -1.0


class EvaluationError(Exception): ...


@dataclass(frozen=True)
class ClassifierReport:
    version: str
    example_count: int | None
    evaluated: int
    answered: int
    accuracy: float
    macro_f1: float
    brier: float
    ece: float
    curve: list[tuple[float, float, float]]
    bins: list[ReliabilityBin]
    operating_points: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "example_count": self.example_count,
            "evaluated": self.evaluated,
            "answered": self.answered,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "brier": self.brier,
            "ece": self.ece,
            "curve": [list(point) for point in self.curve],
            "bins": [
                {
                    "lower": b.lower,
                    "upper": b.upper,
                    "count": b.count,
                    "mean_confidence": b.mean_confidence,
                    "accuracy": b.accuracy,
                }
                for b in self.bins
            ],
            "operating_points": list(self.operating_points),
        }


IndexReport = ClassifierReport


@dataclass(frozen=True)
class CascadeReport:
    evaluated: int
    tier1_only: dict
    tier1_and_tier2: dict
    escalated: int
    recovered: int
    recovered_correct: int

    def to_dict(self) -> dict:
        return {
            "evaluated": self.evaluated,
            "tier1_only": dict(self.tier1_only),
            "tier1_and_tier2": dict(self.tier1_and_tier2),
            "escalated": self.escalated,
            "recovered": self.recovered,
            "recovered_correct": self.recovered_correct,
        }


@dataclass(frozen=True)
class StagedReport:
    evaluated: int
    stages: list[dict]

    def to_dict(self) -> dict:
        return {
            "evaluated": self.evaluated,
            "stages": [dict(stage) for stage in self.stages],
        }


def _answers(classifier, rows: Sequence[Mapping]) -> list[tuple[str, float]]:
    predictions = classifier.classify_batch([(row["normalized"], {}) for row in rows])
    return [
        (p[0].category, p[0].confidence) if p else (DECLINED, _DECLINED_CONFIDENCE)
        for p in predictions
    ]


def evaluate_classifier(
    classifier,
    rows: Sequence[Mapping],
    *,
    policy=None,
    threshold_name: str = "tau2",
    bins: int = 10,
) -> ClassifierReport:
    if not rows:
        raise EvaluationError("nothing to evaluate: the row set is empty")

    answers = _answers(classifier, rows)
    y_true = np.asarray([row["category"] for row in rows])
    y_pred = np.asarray([category for category, _ in answers])
    confidence = np.asarray([score for _, score in answers], dtype=float)

    answered = y_pred != DECLINED
    correct = (y_pred == y_true) & answered

    from sklearn.metrics import f1_score

    macro_f1 = (
        float(f1_score(y_true[answered], y_pred[answered], average="macro", zero_division=0))
        if answered.any()
        else 0.0
    )

    operating_points = []
    if policy is not None:
        for band in policy.bands:
            tau = float(getattr(band, threshold_name))
            point = precision_coverage_curve(
                y_true, y_pred, confidence, thresholds=np.array([tau])
            )[0]
            operating_points.append(
                {
                    "band_id": band.band_id,
                    "threshold": threshold_name,
                    threshold_name: tau,
                    "precision": point[1],
                    "coverage": point[2],
                }
            )

    return ClassifierReport(
        version=classifier.version,
        example_count=getattr(classifier, "example_count", None),
        evaluated=len(rows),
        answered=int(answered.sum()),
        accuracy=float(correct.sum() / len(rows)),
        macro_f1=macro_f1,
        brier=brier_score(confidence[answered], correct[answered]),
        ece=expected_calibration_error(confidence[answered], correct[answered], bins=bins),
        curve=precision_coverage_curve(y_true, y_pred, confidence),
        bins=reliability_bins(confidence[answered], correct[answered], bins=bins),
        operating_points=operating_points,
    )


def evaluate_index(
    classifier, rows: Sequence[Mapping], *, policy=None, bins: int = 10
) -> ClassifierReport:
    return evaluate_classifier(classifier, rows, policy=policy, threshold_name="tau2", bins=bins)


def _outcome(y_true, y_pred, confidence, floor: float) -> dict:
    coverage = coverage_at(confidence, floor)
    _, precision, _ = precision_coverage_curve(
        y_true, y_pred, confidence, thresholds=np.array([floor])
    )[0]
    covered = confidence >= floor
    correct = (y_pred == y_true) & covered
    total = len(y_true)
    return {
        "coverage": coverage,
        "precision": precision,
        "accuracy": float(correct.sum() / total) if total else 0.0,
    }


def compare_tiers(
    tiers: Sequence[tuple[str, object, float]], rows: Sequence[Mapping]
) -> StagedReport:
    if not rows:
        raise EvaluationError("nothing to evaluate: the row set is empty")
    if not tiers:
        raise EvaluationError("nothing to compare: no tiers given")

    y_true = np.asarray([row["category"] for row in rows], dtype=object)
    first_tau = tiers[0][2]

    y_pred = np.full(len(rows), DECLINED, dtype=object)
    confidence = np.full(len(rows), _DECLINED_CONFIDENCE, dtype=float)
    accepted = np.zeros(len(rows), dtype=bool)

    stages = []
    for stage_index, (name, classifier, tau) in enumerate(tiers):
        pending = np.arange(len(rows)) if stage_index == 0 else np.flatnonzero(~accepted)
        answers = _answers(classifier, [rows[i] for i in pending])

        accepted_here = 0
        accepted_here_correct = 0
        for slot, (category, score) in zip(pending, answers):
            clears = category != DECLINED and score >= tau
            if stage_index == 0:
                y_pred[slot] = category
                confidence[slot] = score
            if clears:
                if stage_index > 0:
                    y_pred[slot] = category
                    confidence[slot] = max(score, first_tau)
                accepted[slot] = True
                accepted_here += 1
                accepted_here_correct += int(category == y_true[slot])

        stages.append(
            {
                "name": name,
                "tau": tau,
                "received": len(pending),
                "accepted": accepted_here,
                "accepted_correct": accepted_here_correct,
                **_outcome(y_true, y_pred, confidence, first_tau),
            }
        )

    return StagedReport(evaluated=len(rows), stages=stages)


def compare_cascade(
    tier1, tier2, rows: Sequence[Mapping], *, tau1: float, tau2: float
) -> CascadeReport:
    report = compare_tiers([("tier1", tier1, tau1), ("tier2", tier2, tau2)], rows)
    first, second = report.stages
    outcome = ("coverage", "precision", "accuracy")
    return CascadeReport(
        evaluated=report.evaluated,
        tier1_only={key: first[key] for key in outcome},
        tier1_and_tier2={key: second[key] for key in outcome},
        escalated=second["received"],
        recovered=second["accepted"],
        recovered_correct=second["accepted_correct"],
    )


__all__ = [
    "CascadeReport",
    "ClassifierReport",
    "EvaluationError",
    "IndexReport",
    "StagedReport",
    "compare_cascade",
    "compare_tiers",
    "evaluate_classifier",
    "evaluate_index",
]
