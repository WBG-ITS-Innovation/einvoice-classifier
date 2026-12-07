from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

TIER_ORDER = ("tier1", "tier2", "tier3")

VERSIONED_COMPONENTS = (*TIER_ORDER, "intake_rule")

CACHE_RUN_KINDS = ("classify_run", "tier3_run")


def check_since(since: datetime | None) -> None:
    if since is not None and since.tzinfo is None:
        raise ValueError("since must be timezone-aware")


@dataclass(frozen=True)
class FunnelRow:
    source: str
    items: int
    share: float


@dataclass(frozen=True)
class StateCount:
    state: str
    items: int


@dataclass(frozen=True)
class TierEscalation:
    tier: str
    reached: int
    escalated: int

    @property
    def rate(self) -> float:
        return self.escalated / self.reached if self.reached else 0.0


@dataclass(frozen=True)
class BandOutcome:
    band_id: str
    state: str
    items: int


@dataclass(frozen=True)
class CacheAdmission:
    lookups: int
    hits: int
    admitted: int
    rejected_weak: int
    rejected_context: int

    @property
    def admission_rate(self) -> float:
        return self.admitted / self.lookups if self.lookups else 0.0


@dataclass(frozen=True)
class BacklogPoint:
    at: datetime
    awaiting_tier3: int


@dataclass(frozen=True)
class LlmSpend:
    spent_usd: float
    reserved_usd: float
    cap_usd: float | None = None

    def with_cap(self, cap_usd: float | None) -> LlmSpend:
        return LlmSpend(self.spent_usd, self.reserved_usd, cap_usd)

    @property
    def remaining_usd(self) -> float | None:
        if self.cap_usd is None:
            return None
        return self.cap_usd - self.spent_usd - self.reserved_usd


WEEK = timedelta(days=7)


def check_aware(name: str, value: datetime) -> None:
    if value.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


def utc_hour(at: datetime) -> datetime:
    return at.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def utc_day(at: datetime) -> datetime:
    return utc_hour(at).replace(hour=0)


HOURLY_HORIZON = timedelta(days=30)


def metric_bucket(at: datetime, now: datetime) -> datetime:
    return utc_day(at) if at < utc_day(now - HOURLY_HORIZON) else utc_hour(at)


def in_window(at: datetime, since: datetime | None, until: datetime | None, now: datetime) -> bool:
    bucket = metric_bucket(at, now)
    if since is not None and bucket < metric_bucket(since, now):
        return False
    return until is None or bucket < until


BACKLOG_DETAIL = WEEK + timedelta(hours=1)
BACKLOG_FULL_DETAIL = timedelta(hours=25)
BACKLOG_STEPS = (timedelta(minutes=10), timedelta(hours=1))
BACKLOG_ORIGIN = datetime(2000, 1, 1, tzinfo=UTC)


def thinned_backlog(since: datetime | None, now: datetime) -> bool:
    return since is None or since < now - BACKLOG_DETAIL


def backlog_step(since: datetime | None, now: datetime) -> timedelta | None:
    if thinned_backlog(since, now):
        return BACKLOG_STEPS[1]
    if since is not None and since < now - BACKLOG_FULL_DETAIL:
        return BACKLOG_STEPS[0]
    return None


def backlog_bucket(at: datetime, step: timedelta) -> datetime:
    return at - (at - BACKLOG_ORIGIN) % step


@dataclass(frozen=True)
class ModelVersionSeen:
    component: str
    version: str
    items: int
    last_seen: datetime


@dataclass(frozen=True)
class ReviewCount:
    reviewed: int
    harvested: int


@dataclass(frozen=True)
class ThroughputPoint:
    hour: datetime
    source: str
    items: int


@dataclass(frozen=True)
class Tier3Outcome:
    hour: datetime
    state: str
    items: int


@dataclass(frozen=True)
class CategoryWeek:
    category: str
    this_week: int
    previous_week: int


@dataclass(frozen=True)
class FailedItem:
    invoice_id: str
    line_no: int
    description: str
    error: str | None
    arrived_at: datetime
    finalized_at: datetime | None


CONFIDENCE_BINS = 10


def check_window(start: datetime, end: datetime) -> None:
    check_aware("start", start)
    check_aware("end", end)
    if end < start:
        raise ValueError("end must not be earlier than start")


def confidence_bin(confidence: float) -> int:
    return min(max(int(confidence * CONFIDENCE_BINS), 0), CONFIDENCE_BINS - 1)


@dataclass(frozen=True)
class CategoryCount:
    category: str
    items: int


@dataclass(frozen=True)
class ConfidenceBin:
    tier: str
    bin: int
    items: int
    confidence_sum: float
