from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from einvoice.conformance._fixtures import _item, _items, _later, _now, _result
from einvoice.conformance.metrics._base import MetricsStoreContractBase
from einvoice.metrics import CategoryCount, CategoryWeek, utc_hour
from einvoice.types import ABSTAINED, ItemState, Prediction


class MetricsWindowsContract(MetricsStoreContractBase):
    def _finished(self, store: Any, n: int, **result_kwargs: Any) -> Any:
        store.insert_items(_items(n))
        claimed = store.claim_pending(n)
        for item in claimed:
            store.record_result(_result(item, **result_kwargs))
        return claimed

    def test_category_weeks_split_the_two_weeks_before_now(self) -> None:
        metrics, store, _ = self.make_store()
        self._finished(store, 2, category="alimentos")

        assert metrics.category_weeks(_later()) == [
            CategoryWeek(category="alimentos", this_week=2, previous_week=0)
        ]
        assert metrics.category_weeks(_later() + timedelta(days=7)) == [
            CategoryWeek(category="alimentos", this_week=0, previous_week=2)
        ]
        assert metrics.category_weeks(_later() + timedelta(days=14)) == []
        assert metrics.category_weeks(_now() - timedelta(hours=1)) == []

    def test_category_weeks_count_a_reviewed_item_under_the_reviewers_category(self) -> None:
        metrics, store, _ = self.make_store()
        [item] = self._finished(store, 1, state=ItemState.LOW_CONFIDENCE, category="alimentos")
        store.record_review(
            item.invoice_id, item.line_no, category="bebidas", by="a@example.org", at=_now()
        )

        assert metrics.category_weeks(_later()) == [
            CategoryWeek(category="bebidas", this_week=1, previous_week=0)
        ]

    def test_category_weeks_order_by_this_weeks_count(self) -> None:
        metrics, store, _ = self.make_store()
        self._finished(store, 1, category="bebidas")
        store.insert_items([_item("INV-X", 1), _item("INV-Y", 1)])
        for item in store.claim_pending(2):
            store.record_result(_result(item, category="alimentos"))

        assert [r.category for r in metrics.category_weeks(_later())] == ["alimentos", "bebidas"]

    def test_category_weeks_refuse_a_naive_now(self) -> None:
        metrics, _, _ = self.make_store()
        with pytest.raises(ValueError, match="now must be timezone-aware"):
            metrics.category_weeks(datetime(2026, 1, 1))  # noqa: DTZ001 - the naive value is the input under test

    def _window(self) -> tuple[datetime, datetime]:
        return _now() - timedelta(hours=1), _later()

    def test_category_counts_count_the_pipelines_category_in_the_window(self) -> None:
        metrics, store, _ = self.make_store()
        self._finished(store, 2, category="alimentos")
        start, end = self._window()

        assert metrics.category_counts(start, end) == [CategoryCount("alimentos", 2)]
        assert metrics.category_counts(end, end + timedelta(days=7)) == []
        assert metrics.category_counts(start - timedelta(days=7), start) == []

    def test_category_counts_keep_the_pipelines_category_after_a_review(self) -> None:
        metrics, store, _ = self.make_store()
        [_done] = self._finished(store, 1, state=ItemState.DONE, category="alimentos")
        store.insert_items([_item("INV-LOW", 1)])
        [low] = store.claim_pending(1)
        store.record_result(
            _result(low, state=ItemState.LOW_CONFIDENCE, category=None, source=None)
        )
        store.record_review(
            low.invoice_id, low.line_no, category="bebidas", by="a@example.org", at=_now()
        )

        assert metrics.category_counts(*self._window()) == [CategoryCount("alimentos", 1)]

    def test_category_counts_order_by_category_code_point(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item("INV-B", 1), _item("INV-Z", 1), _item("INV-A", 1)])
        b, z, a = store.claim_pending(3)
        store.record_result(_result(b, category="bebidas"))
        store.record_result(_result(z, category="Zumos"))
        store.record_result(_result(a, category="alimentos"))

        assert [r.category for r in metrics.category_counts(*self._window())] == [
            "Zumos",
            "alimentos",
            "bebidas",
        ]

    def test_category_counts_refuse_a_naive_or_reversed_window(self) -> None:
        metrics, _, _ = self.make_store()
        start, end = self._window()
        with pytest.raises(ValueError, match="start must be timezone-aware"):
            metrics.category_counts(datetime(2026, 1, 1), end)  # noqa: DTZ001 - the naive value is the input under test
        with pytest.raises(ValueError, match="end must not be earlier than start"):
            metrics.category_counts(end, start)

    def test_confidence_bins_count_each_tiers_top_confidence(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(4))
        pair, single, certain, declined = store.claim_pending(4)
        store.record_result(
            replace(
                _result(pair, source="tier2"),
                tier_predictions={
                    "tier1": [Prediction("alimentos", 0.25), Prediction("bebidas", 0.35)],
                    "tier2": [Prediction("alimentos", 0.0)],
                },
            )
        )
        store.record_result(
            replace(
                _result(single, source="tier1"),
                tier_predictions={"tier1": [Prediction("alimentos", 0.3)]},
            )
        )
        store.record_result(
            replace(
                _result(certain, source="tier1"),
                tier_predictions={"tier1": [Prediction("alimentos", 1.0)]},
            )
        )
        store.record_result(_result(declined, source="tier2", tier1_declined=True))

        bins = metrics.confidence_bins(*self._window())

        assert [(b.tier, b.bin, b.items) for b in bins] == [
            ("tier1", 3, 2),
            ("tier1", 9, 1),
            ("tier2", 0, 1),
            ("tier2", 8, 1),
        ]
        assert bins[0].confidence_sum == pytest.approx(0.65)
        assert bins[1].confidence_sum == pytest.approx(1.0)

    def test_confidence_bins_leave_out_an_abstention(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(2))
        abstained, disagreed = store.claim_pending(2)
        for item, answer in ((abstained, ABSTAINED), (disagreed, "bebidas")):
            store.record_result(
                replace(
                    _result(item, state=ItemState.LOW_CONFIDENCE, category=None),
                    tier_predictions={"tier3": [Prediction(answer, 0.0)]},
                )
            )

        bins = metrics.confidence_bins(*self._window())

        assert [(b.tier, b.bin, b.items) for b in bins] == [("tier3", 0, 1)]

    def test_confidence_bins_count_every_attempt(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            replace(
                _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None),
                tier_predictions={"tier1": [Prediction("alimentos", 0.45)]},
            )
        )
        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        assert store.requeue(stalled, max_retries=3) is ItemState.PENDING
        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.DONE, source="tier1"))

        assert [(b.tier, b.bin, b.items) for b in metrics.confidence_bins(*self._window())] == [
            ("tier1", 4, 1),
            ("tier1", 9, 1),
        ]

    def test_confidence_bins_read_only_the_window(self) -> None:
        metrics, store, _ = self.make_store()
        self._finished(store, 1, source="tier1")
        start, end = self._window()

        assert metrics.confidence_bins(end, end + timedelta(days=7)) == []
        assert metrics.confidence_bins(start - timedelta(days=7), start) == []
        with pytest.raises(ValueError, match="end must be timezone-aware"):
            metrics.confidence_bins(start, datetime(2026, 1, 1))  # noqa: DTZ001 - the naive value is the input under test

    def test_tier_escalation_reads_a_bounded_window(self) -> None:
        metrics, store, _ = self.make_store()
        self._finished(store, 2, source="tier2")
        start, end = self._window()

        assert [(r.tier, r.reached) for r in metrics.tier_escalation(start, end)] == [
            ("tier1", 2),
            ("tier2", 2),
        ]
        with pytest.raises(ValueError, match="until must be timezone-aware"):
            metrics.tier_escalation(start, datetime(2026, 1, 1))  # noqa: DTZ001 - the naive value is the input under test

    def test_tier_escalation_holds_the_hours_from_since_up_to_until(self) -> None:
        metrics, store, _ = self.make_store()
        [item] = self._finished(store, 1, source="tier1")
        hour = utc_hour(store.predictions(item.invoice_id, item.line_no)[0]["recorded_at"])

        assert metrics.tier_escalation(None, hour) == []
        assert metrics.tier_escalation(hour - timedelta(hours=1), hour) == []
        assert [r.tier for r in metrics.tier_escalation(hour, hour + timedelta(hours=1))] == [
            "tier1"
        ]

    def test_windows_start_on_the_hour(self) -> None:
        metrics, store, _ = self.make_store()
        arrived = _now()
        store.insert_items([_item(arrived_at=arrived)])
        [item] = store.claim_pending(1)
        store.record_result(_result(item, category="alimentos", source="tier1"))
        finalized = store.get_result(item.invoice_id, item.line_no).finalized_at
        produced = store.predictions(item.invoice_id, item.line_no)[0]["recorded_at"]

        def last_moment_of(at: datetime) -> datetime:
            return utc_hour(at) + timedelta(hours=1, microseconds=-1)

        def next_hour(at: datetime) -> datetime:
            return utc_hour(at) + timedelta(hours=1)

        late = last_moment_of(arrived)
        assert [r.source for r in metrics.funnel(late)] == ["tier1"]
        assert [(r.state, r.items) for r in metrics.states(late)] == [("DONE", 1)]
        assert [(o.band_id, o.items) for o in metrics.band_outcomes(late)] == [("standard", 1)]
        assert metrics.funnel(next_hour(arrived)) == []

        late = last_moment_of(finalized)
        assert [(p.source, p.items) for p in metrics.throughput(late)] == [("tier1", 1)]
        assert [(v.version, v.items) for v in metrics.model_versions(late)] == [("stub-1", 1)]
        assert metrics.category_counts(late, late) == [CategoryCount("alimentos", 1)]
        assert metrics.throughput(next_hour(finalized)) == []

        late = last_moment_of(produced)
        assert [(r.tier, r.reached) for r in metrics.tier_escalation(late, late)] == [("tier1", 1)]
        assert [(b.tier, b.items) for b in metrics.confidence_bins(late, late)] == [("tier1", 1)]
        assert metrics.tier_escalation(next_hour(produced)) == []

    def test_category_counts_hold_the_hours_from_start_up_to_end(self) -> None:
        metrics, store, _ = self.make_store()
        [item] = self._finished(store, 1, category="alimentos")
        hour = utc_hour(store.get_result(item.invoice_id, item.line_no).finalized_at)

        assert metrics.category_counts(hour - timedelta(hours=1), hour) == []
        assert metrics.category_counts(hour, hour + timedelta(hours=1)) == [
            CategoryCount("alimentos", 1)
        ]

    def test_category_counts_leave_out_an_item_tier3_decided(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item("INV-1", 1), _item("INV-3", 1)])
        first, third = store.claim_pending(2)
        store.record_result(_result(first, category="alimentos", source="tier1"))
        store.record_result(_result(third, category="bebidas", source="tier3"))

        assert metrics.category_counts(*self._window()) == [CategoryCount("alimentos", 1)]

    def test_confidence_bins_hold_the_hours_from_start_up_to_end(self) -> None:
        metrics, store, _ = self.make_store()
        [item] = self._finished(store, 1, source="tier1")
        hour = utc_hour(store.predictions(item.invoice_id, item.line_no)[0]["recorded_at"])

        assert metrics.confidence_bins(hour - timedelta(hours=1), hour) == []
        assert [
            (b.tier, b.items) for b in metrics.confidence_bins(hour, hour + timedelta(hours=1))
        ] == [("tier1", 1)]

    def test_confidence_bins_ignore_a_tier_outside_the_cascade(self) -> None:
        metrics, store, _ = self.make_store()
        [item] = self._finished(store, 1, source="tier1")
        store.append_predictions(item, "tier9", [Prediction("alimentos", 0.5)], attempt=2)

        assert [b.tier for b in metrics.confidence_bins(*self._window())] == ["tier1"]
