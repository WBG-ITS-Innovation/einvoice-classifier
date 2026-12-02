from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice.conformance.metrics._base import MetricsStoreContractBase
from einvoice.metrics import backlog_bucket, backlog_step, utc_hour


class MetricsRunsContract(MetricsStoreContractBase):
    def test_cache_admission_is_zeros_when_nothing_was_recorded(self) -> None:
        metrics, _, _ = self.make_store()

        admission = metrics.cache_admission()

        assert admission.lookups == 0
        assert admission.admission_rate == 0.0

    def test_cache_admission_sums_across_runs(self) -> None:
        metrics, _, audit = self.make_store()
        for _ in range(2):
            audit.record(
                "classify_run",
                {
                    "cache": {
                        "lookups": 10,
                        "hits": 8,
                        "admitted": 6,
                        "rejected_weak": 1,
                        "rejected_context": 1,
                    }
                },
            )

        admission = metrics.cache_admission()

        assert admission.lookups == 20
        assert admission.admitted == 12
        assert admission.rejected_weak == 2
        assert admission.admission_rate == pytest.approx(0.6)

    def test_cache_admission_counts_the_tier_3_pass_too(self) -> None:
        metrics, _, audit = self.make_store()
        audit.record(
            "classify_run",
            {
                "cache": {
                    "lookups": 10,
                    "hits": 8,
                    "admitted": 6,
                    "rejected_weak": 1,
                    "rejected_context": 1,
                }
            },
        )
        audit.record(
            "tier3_run",
            {
                "cache": {
                    "lookups": 4,
                    "hits": 3,
                    "admitted": 2,
                    "rejected_weak": 1,
                    "rejected_context": 0,
                }
            },
        )

        admission = metrics.cache_admission()

        assert admission.lookups == 14
        assert admission.hits == 11
        assert admission.admitted == 8
        assert admission.rejected_weak == 2

    def test_backlog_trend_is_oldest_first(self) -> None:
        metrics, _, audit = self.make_store()
        audit.record("backlog_snapshot", {"awaiting_tier3": 5})
        audit.record("backlog_snapshot", {"awaiting_tier3": 3})

        points = metrics.backlog_trend(datetime.now(UTC) - timedelta(hours=1))

        assert [p.awaiting_tier3 for p in points] == [5, 3]
        assert points[0].at <= points[1].at

    def test_a_backlog_window_of_up_to_a_day_keeps_every_snapshot(self) -> None:
        metrics, _, audit = self.make_store()
        for depth in (5, 4, 3):
            audit.record("backlog_snapshot", {"awaiting_tier3": depth})

        day = metrics.backlog_trend(datetime.now(UTC) - timedelta(hours=24))

        assert [p.awaiting_tier3 for p in day] == [5, 4, 3]

    def test_a_week_s_backlog_keeps_the_last_snapshot_of_each_ten_minutes(self) -> None:
        metrics, _, audit = self.make_store()
        for depth in (5, 4, 3):
            audit.record("backlog_snapshot", {"awaiting_tier3": depth})
        every = metrics.backlog_trend(datetime.now(UTC) - timedelta(hours=1))
        last_of_each_step = {backlog_bucket(p.at, timedelta(minutes=10)): p for p in every}

        week = metrics.backlog_trend(datetime.now(UTC) - timedelta(days=7))

        assert week == list(last_of_each_step.values())
        assert len(every) == 3

    def test_a_longer_backlog_window_keeps_the_last_snapshot_of_each_hour(self) -> None:
        metrics, _, audit = self.make_store()
        for depth in (5, 4, 3):
            audit.record("backlog_snapshot", {"awaiting_tier3": depth})
        every = metrics.backlog_trend(datetime.now(UTC) - timedelta(hours=1))
        last_of_each_hour = {utc_hour(p.at): p for p in every}

        for since in (None, datetime.now(UTC) - timedelta(days=8)):
            thinned = metrics.backlog_trend(since)
            assert thinned == list(last_of_each_hour.values()), since
        assert len(every) == 3

    def test_a_thinned_backlog_buckets_on_the_utc_clock(self) -> None:
        on_the_hour = datetime(2026, 3, 4, 5, 0, tzinfo=UTC)
        later = on_the_hour + timedelta(minutes=27, seconds=13)

        assert backlog_bucket(later, timedelta(hours=1)) == on_the_hour
        assert backlog_bucket(later, timedelta(minutes=10)) == on_the_hour + timedelta(minutes=20)
        assert backlog_step(on_the_hour - timedelta(hours=24), on_the_hour) is None
        assert backlog_step(on_the_hour - timedelta(days=7), on_the_hour) == timedelta(minutes=10)
        assert backlog_step(on_the_hour - timedelta(days=8), on_the_hour) == timedelta(hours=1)
        assert backlog_step(None, on_the_hour) == timedelta(hours=1)

    def test_tier3_outcomes_is_empty_when_no_pass_was_recorded(self) -> None:
        metrics, _, audit = self.make_store()
        audit.record("backlog_snapshot", {"awaiting_tier3": 5})

        assert metrics.tier3_outcomes() == []

    def test_tier3_outcomes_sums_each_state_across_passes(self) -> None:
        metrics, _, audit = self.make_store()
        audit.record("tier3_run", {"processed": 4, "by_state": {"DONE": 3, "LOW_CONFIDENCE": 1}})
        audit.record("tier3_run", {"processed": 3, "by_state": {"FAILED": 1, "DONE": 2}})
        audit.record("tier3_run", {"processed": 0, "by_state": {}})
        audit.record("tier3_run", {"processed": 0})
        audit.record("tier3_run", {"processed": 0, "by_state": {"OUT_OF_SCOPE": 0}})
        audit.record("classify_run", {"processed": 9, "by_state": {"DONE": 9}})

        outcomes = metrics.tier3_outcomes()

        totals: dict[str, int] = {}
        for outcome in outcomes:
            totals[outcome.state] = totals.get(outcome.state, 0) + outcome.items
        assert totals == {"DONE": 5, "FAILED": 1, "LOW_CONFIDENCE": 1}, totals
        assert [(o.hour, o.state) for o in outcomes] == sorted((o.hour, o.state) for o in outcomes)
        for outcome in outcomes:
            assert outcome.hour.utcoffset() == timedelta(0)
            assert (outcome.hour.minute, outcome.hour.second, outcome.hour.microsecond) == (0, 0, 0)
