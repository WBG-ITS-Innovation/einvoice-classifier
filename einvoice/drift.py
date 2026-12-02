from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from einvoice import config
from einvoice.metrics import TIER_ORDER, WEEK, ConfidenceBin, check_aware, utc_hour

BASELINE_WEEKS = 4

CATEGORY_SHIFT = "category_shift"
CONFIDENCE_SHIFT = "confidence_shift"
ESCALATION_CREEP = "escalation_creep"


@dataclass(frozen=True)
class DriftSettings:
    category_divergence: float = 0.05
    confidence_drop: float = 0.05
    escalation_rise: float = 0.05
    min_items: int = 5000


@dataclass(frozen=True)
class DriftWindows:
    current_start: datetime
    baseline_start: datetime
    end: datetime

    @classmethod
    def ending(cls, now: datetime) -> DriftWindows:
        check_aware("now", now)
        week_ago = now - WEEK
        current_start = utc_hour(week_ago)
        if current_start < week_ago:
            current_start += timedelta(hours=1)
        return cls(
            current_start=current_start,
            baseline_start=current_start - BASELINE_WEEKS * WEEK,
            end=now,
        )


@dataclass(frozen=True)
class DriftSignal:
    signal: str
    subject: str
    current: float | None
    baseline: float | None
    value: float | None
    threshold: float
    current_items: int
    baseline_items: int

    @property
    def measured(self) -> bool:
        return self.value is not None

    @property
    def fired(self) -> bool:
        if self.value is None:
            return False
        return self.value >= self.threshold or math.isclose(
            self.value, self.threshold, abs_tol=1e-12
        )


def jensen_shannon(p: Mapping[str, int], q: Mapping[str, int]) -> float:
    p_total = sum(p.values())
    q_total = sum(q.values())
    if p_total <= 0 or q_total <= 0:
        raise ValueError("both distributions need at least one item")
    divergence = 0.0
    for key in set(p) | set(q):
        a = p.get(key, 0) / p_total
        b = q.get(key, 0) / q_total
        m = (a + b) / 2
        if a:
            divergence += a * math.log2(a / m) / 2
        if b:
            divergence += b * math.log2(b / m) / 2
    return min(max(divergence, 0.0), 1.0)


def _enough(settings: DriftSettings, *counts: int) -> bool:
    return all(n >= settings.min_items for n in counts)


def category_shift(metrics, windows: DriftWindows, settings: DriftSettings) -> DriftSignal:
    current = {
        r.category: r.items for r in metrics.category_counts(windows.current_start, windows.end)
    }
    baseline = {
        r.category: r.items
        for r in metrics.category_counts(windows.baseline_start, windows.current_start)
    }
    current_items, baseline_items = sum(current.values()), sum(baseline.values())
    value = (
        jensen_shannon(current, baseline)
        if _enough(settings, current_items, baseline_items)
        else None
    )
    return DriftSignal(
        signal=CATEGORY_SHIFT,
        subject="categories",
        current=None,
        baseline=None,
        value=value,
        threshold=settings.category_divergence,
        current_items=current_items,
        baseline_items=baseline_items,
    )


def _confidence_totals(rows) -> tuple[Counter, Counter]:
    items: Counter = Counter()
    sums: Counter = Counter()
    for row in rows:
        items[row.tier] += row.items
        sums[row.tier] += row.confidence_sum
    return items, sums


def confidence_shift(current_bins, baseline_bins, settings: DriftSettings) -> list[DriftSignal]:
    current_items, current_sums = _confidence_totals(current_bins)
    baseline_items, baseline_sums = _confidence_totals(baseline_bins)
    signals = []
    for tier in TIER_ORDER:
        if not current_items[tier] and not baseline_items[tier]:
            continue
        current = current_sums[tier] / current_items[tier] if current_items[tier] else None
        baseline = baseline_sums[tier] / baseline_items[tier] if baseline_items[tier] else None
        measured = _enough(settings, current_items[tier], baseline_items[tier])
        signals.append(
            DriftSignal(
                signal=CONFIDENCE_SHIFT,
                subject=tier,
                current=current,
                baseline=baseline,
                value=baseline - current if measured else None,
                threshold=settings.confidence_drop,
                current_items=current_items[tier],
                baseline_items=baseline_items[tier],
            )
        )
    return signals


def escalation_creep(metrics, windows: DriftWindows, settings: DriftSettings) -> DriftSignal:
    def tier1(rows):
        return next((r for r in rows if r.tier == "tier1"), None)

    current = tier1(metrics.tier_escalation(windows.current_start, windows.end))
    baseline = tier1(metrics.tier_escalation(windows.baseline_start, windows.current_start))
    current_items = current.reached if current else 0
    baseline_items = baseline.reached if baseline else 0
    measured = _enough(settings, current_items, baseline_items)
    return DriftSignal(
        signal=ESCALATION_CREEP,
        subject="tier1",
        current=current.rate if current else None,
        baseline=baseline.rate if baseline else None,
        value=current.rate - baseline.rate if measured else None,
        threshold=settings.escalation_rise,
        current_items=current_items,
        baseline_items=baseline_items,
    )


@dataclass(frozen=True)
class DriftReading:
    signals: list[DriftSignal]
    current_bins: list[ConfidenceBin]
    baseline_bins: list[ConfidenceBin]


def read_drift(metrics, now: datetime, settings: DriftSettings) -> DriftReading:
    windows = DriftWindows.ending(now)
    current_bins = metrics.confidence_bins(windows.current_start, windows.end)
    baseline_bins = metrics.confidence_bins(windows.baseline_start, windows.current_start)
    return DriftReading(
        signals=[
            category_shift(metrics, windows, settings),
            *confidence_shift(current_bins, baseline_bins, settings),
            escalation_creep(metrics, windows, settings),
        ],
        current_bins=current_bins,
        baseline_bins=baseline_bins,
    )


def drift_signals(metrics, now: datetime, settings: DriftSettings) -> list[DriftSignal]:
    return read_drift(metrics, now, settings).signals


SETTING_NAMES = {
    "category_divergence": "EINVOICE_DRIFT_CATEGORY_DIVERGENCE",
    "confidence_drop": "EINVOICE_DRIFT_CONFIDENCE_DROP",
    "escalation_rise": "EINVOICE_DRIFT_ESCALATION_RISE",
    "min_items": "EINVOICE_DRIFT_MIN_ITEMS",
}


def resolve_drift(env: Mapping[str, str] | None = None) -> DriftSettings:
    values: dict[str, float | int] = {}
    errors: list[str] = []
    for field, name in SETTING_NAMES.items():
        raw = config.get(name, env)
        if field == "min_items":
            try:
                parsed = int(raw)
            except (TypeError, ValueError):
                errors.append(f"{name} must be a whole number, got {raw!r}")
                continue
            if parsed < 1:
                errors.append(f"{name} must be at least 1, got {parsed}")
                continue
        else:
            try:
                parsed = float(raw)
            except (TypeError, ValueError):
                errors.append(f"{name} must be a number, got {raw!r}")
                continue
            if not 0 < parsed <= 1:
                errors.append(f"{name} must be greater than 0 and at most 1, got {parsed}")
                continue
        values[field] = parsed
    if errors:
        raise ValueError("invalid drift configuration:\n" + "\n".join(errors))
    return DriftSettings(**values)


def status(signal: DriftSignal) -> str:
    if not signal.measured:
        return "not measured"
    return "fired" if signal.fired else "ok"


def label(signal: DriftSignal) -> str:
    if signal.signal == CATEGORY_SHIFT:
        return "Category mix"
    tier = signal.subject.replace("tier", "Tier ")
    if signal.signal == CONFIDENCE_SHIFT:
        return f"{tier} confidence"
    return f"{tier} escalation"


def reading(signal: DriftSignal, settings: DriftSettings) -> str:
    if not signal.measured:
        return (
            f"needs {settings.min_items:,} items in each window; "
            f"has {signal.current_items:,} this week and {signal.baseline_items:,} before"
        )
    if signal.signal == CATEGORY_SHIFT:
        return f"divergence {signal.value:.3f} (fires at {signal.threshold:.3f})"
    if signal.signal == CONFIDENCE_SHIFT:
        return (
            f"mean {signal.current:.3f} against {signal.baseline:.3f} "
            f"(fires on a drop of {signal.threshold:.3f})"
        )
    return (
        f"rate {signal.current:.1%} against {signal.baseline:.1%} "
        f"(fires on a rise of {signal.threshold * 100:.1f} points)"
    )
