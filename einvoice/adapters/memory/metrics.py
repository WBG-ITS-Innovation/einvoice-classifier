from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

from einvoice.adapters.memory.audit import InMemoryAuditLog
from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.adapters.memory.items import InMemoryItemStore, _key, _Record
from einvoice.adapters.memory.spend import InMemorySpendStore
from einvoice.llm.spend import DEFAULT_STALE_AFTER, check_period
from einvoice.metrics import (
    CACHE_RUN_KINDS,
    TIER_ORDER,
    VERSIONED_COMPONENTS,
    WEEK,
    BacklogPoint,
    BandOutcome,
    CacheAdmission,
    CategoryCount,
    CategoryWeek,
    ConfidenceBin,
    FailedItem,
    FunnelRow,
    LlmSpend,
    ModelVersionSeen,
    ReviewCount,
    StateCount,
    ThroughputPoint,
    Tier3Outcome,
    TierEscalation,
    backlog_bucket,
    backlog_step,
    check_aware,
    check_window,
    confidence_bin,
    in_window,
    metric_bucket,
    utc_hour,
)
from einvoice.ports import StoreCapabilities
from einvoice.types import ABSTAINED, ItemState


class InMemoryMetricsStore:
    def __init__(
        self,
        item_store: InMemoryItemStore,
        audit: InMemoryAuditLog,
        spend: InMemorySpendStore | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self._items = item_store
        self._audit = audit
        self._spend = spend
        self._now = now or (lambda: datetime.now(UTC))

    def llm_spend(self, period: str) -> LlmSpend | None:
        check_period(period)
        if self._spend is None or not self._spend.has_rows(period):
            return None
        return LlmSpend(
            spent_usd=self._spend.spent(period),
            reserved_usd=self._spend.reserved(period, stale_after=DEFAULT_STALE_AFTER),
        )

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    @staticmethod
    def _check(since: datetime | None) -> None:
        if since is not None and since.tzinfo is None:
            raise ValueError("since must be timezone-aware")

    def _arrived_since(self, since: datetime | None) -> Iterator[_Record]:
        now = self._now()
        for record in self._items.all_records():
            if in_window(record.arrived_at, since, None, now):  # type: ignore[arg-type]
                yield record

    def funnel(self, since: datetime | None = None) -> list[FunnelRow]:
        self._check(since)
        counts = Counter(
            record.result.final_source
            for record in self._arrived_since(since)
            if record.result is not None and record.result.final_source is not None
        )
        total = sum(counts.values())
        return [
            FunnelRow(source=source, items=n, share=n / total if total else 0.0)
            for source, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    def states(self, since: datetime | None = None) -> list[StateCount]:
        self._check(since)
        counts = Counter(record.state for record in self._arrived_since(since))
        return [
            StateCount(state=str(state), items=n)
            for state, n in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        ]

    def tier_escalation(
        self, since: datetime | None = None, until: datetime | None = None
    ) -> list[TierEscalation]:
        self._check(since)
        if until is not None:
            check_aware("until", until)
        now = self._now()
        reached: Counter[str] = Counter()
        escalated: Counter[str] = Counter()
        for record in self._items.all_records():
            for entry in record.predictions:
                if entry["tier"] in TIER_ORDER and in_window(
                    entry["recorded_at"], since, until, now
                ):
                    reached[entry["tier"]] += 1
                    escalated[entry["tier"]] += entry["escalated"]
        return [
            TierEscalation(tier=tier, reached=reached[tier], escalated=escalated[tier])
            for tier in TIER_ORDER
            if reached[tier]
        ]

    def band_outcomes(self, since: datetime | None = None) -> list[BandOutcome]:
        self._check(since)
        counts = Counter(
            (record.result.thresholds.band_id, str(record.state))
            for record in self._arrived_since(since)
            if record.result is not None and record.result.thresholds is not None
        )
        return [
            BandOutcome(band_id=band, state=state, items=n)
            for (band, state), n in sorted(counts.items())
        ]

    def cache_admission(self, since: datetime | None = None) -> CacheAdmission:
        self._check(since)
        totals: Counter[str] = Counter()
        for kind in CACHE_RUN_KINDS:
            for entry in self._audit.entries(kind):
                if since is not None and entry["recorded_at"] < since:
                    continue
                totals.update(entry.get("cache", {}))
        return CacheAdmission(
            lookups=totals["lookups"],
            hits=totals["hits"],
            admitted=totals["admitted"],
            rejected_weak=totals["rejected_weak"],
            rejected_context=totals["rejected_context"],
        )

    def backlog_trend(self, since: datetime | None = None) -> list[BacklogPoint]:
        self._check(since)
        points = sorted(
            (
                BacklogPoint(at=entry["recorded_at"], awaiting_tier3=entry["awaiting_tier3"])
                for entry in self._audit.entries("backlog_snapshot")
                if since is None or entry["recorded_at"] >= since
            ),
            key=lambda p: p.at,
        )
        step = backlog_step(since, self._now())
        if step is None:
            return points
        return list({backlog_bucket(p.at, step): p for p in points}.values())

    def _finalized_in(
        self, since: datetime | None, until: datetime | None = None
    ) -> Iterator[_Record]:
        now = self._now()
        for record in self._items.all_records():
            if record.finalized_at is None or record.result is None:
                continue
            if in_window(record.finalized_at, since, until, now):
                yield record

    def model_versions(self, since: datetime | None = None) -> list[ModelVersionSeen]:
        self._check(since)
        seen: dict[tuple[str, str], list[Any]] = {}
        for record in self._finalized_in(since):
            for component in VERSIONED_COMPONENTS:
                version = (record.result.model_versions or {}).get(component)  # type: ignore[union-attr]
                if version is None:
                    continue
                entry = seen.setdefault((component, version), [0, record.finalized_at])
                entry[0] += 1
                entry[1] = max(entry[1], record.finalized_at)
        rows = [
            ModelVersionSeen(component=c, version=v, items=n, last_seen=last)
            for (c, v), (n, last) in seen.items()
        ]
        return sorted(
            rows,
            key=lambda r: (
                VERSIONED_COMPONENTS.index(r.component),
                -r.last_seen.timestamp(),
                r.version,
            ),
        )

    def reviews(self, since: datetime | None = None) -> ReviewCount:
        self._check(since)
        harvested = {example["item_key"] for example in self._items._examples}
        reviewed = [
            record
            for record in self._items.all_records()
            if record.review is not None and (since is None or record.review.at >= since)
        ]
        return ReviewCount(
            reviewed=len(reviewed),
            harvested=sum(
                1 for r in reviewed if _key(r.item.invoice_id, r.item.line_no) in harvested
            ),
        )

    def throughput(self, since: datetime | None = None) -> list[ThroughputPoint]:
        self._check(since)
        now = self._now()
        counts = Counter(
            (metric_bucket(record.finalized_at, now), record.result.final_source)  # type: ignore[arg-type, union-attr]
            for record in self._finalized_in(since)
            if record.result.final_source is not None  # type: ignore[union-attr]
        )
        return [
            ThroughputPoint(hour=hour, source=source, items=n)
            for (hour, source), n in sorted(counts.items())
        ]

    def tier3_outcomes(self, since: datetime | None = None) -> list[Tier3Outcome]:
        self._check(since)
        counts: Counter[tuple[datetime, str]] = Counter()
        for entry in self._audit.entries("tier3_run"):
            if since is not None and entry["recorded_at"] < since:
                continue
            hour = utc_hour(entry["recorded_at"])
            for state, items in (entry.get("by_state") or {}).items():
                counts[(hour, state)] += items
        return [
            Tier3Outcome(hour=hour, state=state, items=n)
            for (hour, state), n in sorted(counts.items())
            if n > 0
        ]

    def category_weeks(self, now: datetime) -> list[CategoryWeek]:
        check_aware("now", now)
        clock = self._now()
        week = metric_bucket(now - WEEK, clock)
        this_week: Counter[str] = Counter()
        previous_week: Counter[str] = Counter()
        for record in self._finalized_in(now - 2 * WEEK, now):
            category = record.review.category if record.review else record.result.final_category  # type: ignore[union-attr]
            if category is None:
                continue
            if metric_bucket(record.finalized_at, clock) >= week:  # type: ignore[arg-type]
                this_week[category] += 1
            else:
                previous_week[category] += 1
        return [
            CategoryWeek(category=c, this_week=this_week[c], previous_week=previous_week[c])
            for c in sorted(set(this_week) | set(previous_week), key=lambda c: (-this_week[c], c))
        ]

    def recent_failures(self, limit: int) -> list[FailedItem]:
        if limit < 0:
            raise ValueError("limit must not be negative")
        failed = [r for r in self._items.all_records() if r.state is ItemState.FAILED]
        failed.sort(
            key=lambda r: (
                r.finalized_at or r.arrived_at,
                r.item.invoice_id.encode(),
                r.item.line_no,
            ),
            reverse=True,
        )
        return [
            FailedItem(
                invoice_id=r.item.invoice_id,
                line_no=r.item.line_no,
                description=r.item.description,
                error=r.result.error if r.result is not None else None,
                arrived_at=r.arrived_at,  # type: ignore[arg-type]
                finalized_at=r.finalized_at,
            )
            for r in failed[:limit]
        ]

    def category_counts(self, start: datetime, end: datetime) -> list[CategoryCount]:
        check_window(start, end)
        counts = Counter(
            record.result.final_category  # type: ignore[union-attr]
            for record in self._finalized_in(start, end)
            if record.result.final_category is not None  # type: ignore[union-attr]
            and record.result.final_source != "tier3"  # type: ignore[union-attr]
        )
        return [CategoryCount(category=c, items=n) for c, n in sorted(counts.items())]

    def confidence_bins(self, start: datetime, end: datetime) -> list[ConfidenceBin]:
        check_window(start, end)
        now = self._now()
        items: Counter[tuple[str, int]] = Counter()
        sums: Counter[tuple[str, int]] = Counter()
        for record in self._items.all_records():
            for entry in record.predictions:
                scored = [p for p in entry["predictions"] if p.category != ABSTAINED]
                if entry["tier"] not in TIER_ORDER or not scored:
                    continue
                if not in_window(entry["recorded_at"], start, end, now):
                    continue
                top = max(p.confidence for p in scored)
                key = (entry["tier"], confidence_bin(top))
                items[key] += 1
                sums[key] += top
        return [
            ConfidenceBin(tier=tier, bin=b, items=items[(tier, b)], confidence_sum=sums[(tier, b)])
            for tier, b in sorted(items, key=lambda k: (TIER_ORDER.index(k[0]), k[1]))
        ]
