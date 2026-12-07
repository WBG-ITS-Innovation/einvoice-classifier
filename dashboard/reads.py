from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from einvoice.llm.spend import utc_period
from einvoice.ports import MetricsStore

WINDOWS = {"Last 24 hours": 24, "Last 7 days": 24 * 7, "All time": None}
FAILURES_SHOWN = 20


def window_start(window: str, now: datetime) -> datetime | None:
    hours = WINDOWS[window]
    return None if hours is None else now - timedelta(hours=hours)


def read_window(metrics: MetricsStore, window: str, now: datetime) -> dict[str, Any]:
    since = window_start(window, now)
    return {
        "at": now,
        "since": since,
        "funnel": metrics.funnel(since),
        "states": {row.state: row.items for row in metrics.states(since)},
        "escalation": metrics.tier_escalation(since),
        "bands": metrics.band_outcomes(since),
        "admission": metrics.cache_admission(since),
        "trend": metrics.backlog_trend(since),
        "outcomes": metrics.tier3_outcomes(since),
        "throughput": metrics.throughput(since),
        "weeks": metrics.category_weeks(now),
        "versions": metrics.model_versions(since),
        "failures": metrics.recent_failures(FAILURES_SHOWN),
        "reviews": metrics.reviews(since),
        "spend": metrics.llm_spend(utc_period(now)),
        "spend_period": utc_period(now),
    }
