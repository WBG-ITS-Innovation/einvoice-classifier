from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice.conformance._fixtures import _item, _result
from einvoice.conformance.metrics._base import MetricsStoreContractBase
from einvoice.metrics import utc_hour
from einvoice.types import ItemState


class MetricsSinceContract(MetricsStoreContractBase):
    def test_since_filters_escalation_on_the_prediction_not_the_arrival(self) -> None:
        metrics, store, _ = self.make_store()
        boundary = utc_hour(datetime.now(UTC))
        arrived = boundary - timedelta(minutes=30)
        store.insert_items([_item(arrived_at=arrived)])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.DONE, source="tier1"))

        assert metrics.funnel(since=boundary) == [], (
            "funnel filters on the item's arrival, which precedes the boundary"
        )
        escalation = metrics.tier_escalation(since=boundary)
        assert [row.tier for row in escalation] == ["tier1"], (
            "escalation filters on the prediction's own timestamp, which follows the boundary"
        )
        assert escalation[0].reached == 1, "a tier reported with no items reached is not a pass"

    def test_since_is_measured_against_the_arrival_time_the_item_carries(self) -> None:
        metrics, store, _ = self.make_store()
        after_arrival = utc_hour(datetime.now(UTC))
        arrived = after_arrival - timedelta(minutes=30)
        before_arrival = after_arrival - timedelta(hours=1)
        store.insert_items([_item(arrived_at=arrived)])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.DONE, source="tier1"))

        assert metrics.funnel(since=after_arrival) == []
        assert metrics.states(since=after_arrival) == []
        assert metrics.band_outcomes(since=after_arrival) == []

        assert [row.source for row in metrics.funnel(since=before_arrival)] == ["tier1"]
        assert [row.state for row in metrics.states(since=before_arrival)] == ["DONE"]
        assert [o.band_id for o in metrics.band_outcomes(since=before_arrival)] == ["standard"]

    def test_since_excludes_everything_written_before_it(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.DONE, source="tier1"))

        future = datetime.now(UTC) + timedelta(hours=1)

        assert metrics.funnel(since=future) == []
        assert metrics.tier_escalation(since=future) == []
        assert metrics.states(since=future) == []

    @pytest.mark.parametrize(
        "method",
        [
            "funnel",
            "states",
            "tier_escalation",
            "band_outcomes",
            "cache_admission",
            "backlog_trend",
            "tier3_outcomes",
        ],
    )
    def test_a_naive_datetime_is_caller_misuse(self, method: str) -> None:
        metrics, _, _ = self.make_store()

        with pytest.raises(ValueError):
            getattr(metrics, method)(since=datetime(2026, 1, 1))  # noqa: DTZ001 - the naive value is the input under test

    def test_every_method_honours_since(self) -> None:
        metrics, store, audit = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.DONE, source="tier1"))
        audit.record(
            "classify_run",
            {
                "cache": {
                    "lookups": 5,
                    "hits": 4,
                    "admitted": 3,
                    "rejected_weak": 1,
                    "rejected_context": 0,
                }
            },
        )
        audit.record("backlog_snapshot", {"awaiting_tier3": 7})
        audit.record("tier3_run", {"processed": 2, "by_state": {"DONE": 2}})

        future = datetime.now(UTC) + timedelta(hours=1)

        assert metrics.funnel(since=future) == []
        assert metrics.states(since=future) == []
        assert metrics.tier_escalation(since=future) == []
        assert metrics.band_outcomes(since=future) == []
        assert metrics.backlog_trend(since=future) == []
        assert metrics.cache_admission(since=future).lookups == 0

        assert metrics.tier3_outcomes(since=future) == []

        assert metrics.cache_admission().lookups == 5
        assert len(metrics.backlog_trend()) == 1
        assert sum(o.items for o in metrics.tier3_outcomes()) == 2
