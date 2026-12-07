from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from einvoice.conformance._fixtures import _item, _items, _later, _now, _result
from einvoice.conformance.metrics._base import MetricsStoreContractBase
from einvoice.metrics import ReviewCount, TierEscalation, utc_hour
from einvoice.types import REVIEWER_OUT_OF_SCOPE, ItemState, Prediction


class MetricsOutcomesContract(MetricsStoreContractBase):
    def test_funnel_counts_items_not_prediction_rows(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        claimed = store.claim_pending(3)
        store.record_result(_result(claimed[0], state=ItemState.DONE, source="cache"))
        store.record_result(_result(claimed[1], state=ItemState.DONE, source="cache"))
        store.record_result(_result(claimed[2], state=ItemState.DONE, source="tier1"))

        rows = {row.source: row for row in metrics.funnel()}

        assert rows["cache"].items == 2
        assert rows["tier1"].items == 1
        assert rows["cache"].share == pytest.approx(2 / 3)

    def test_funnel_counts_an_intake_rule_as_its_own_source(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        claimed = store.claim_pending(3)
        store.record_result(_result(claimed[0], source="intake_rule", category="servicios"))
        store.record_result(_result(claimed[1], source="intake_rule", category="servicios"))
        store.record_result(_result(claimed[2], state=ItemState.DONE, source="cache"))

        rows = {row.source: row for row in metrics.funnel()}

        assert rows["intake_rule"].items == 2
        assert rows["intake_rule"].share == pytest.approx(2 / 3)
        assert rows["cache"].items == 1

    def test_funnel_is_ordered_largest_first(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        claimed = store.claim_pending(3)
        store.record_result(_result(claimed[0], state=ItemState.DONE, source="tier1"))
        store.record_result(_result(claimed[1], state=ItemState.DONE, source="cache"))
        store.record_result(_result(claimed[2], state=ItemState.DONE, source="cache"))

        assert [row.source for row in metrics.funnel()] == ["cache", "tier1"]

    def test_escalation_counts_a_deferred_item_whose_final_source_is_null(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(2))
        claimed = store.claim_pending(2)
        store.record_result(
            _result(claimed[0], state=ItemState.AWAITING_TIER3, category=None, source=None)
        )
        store.record_result(_result(claimed[1], state=ItemState.DONE, source="tier1"))

        tier1 = next(t for t in metrics.tier_escalation() if t.tier == "tier1")

        assert tier1.reached == 2, "both items ran tier 1"
        assert tier1.escalated == 1, "the deferred item escalated and was not counted"
        assert tier1.rate == pytest.approx(0.5)

    def test_a_tier_that_ran_and_declined_still_counts_as_reached(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            _result(item, state=ItemState.DONE, source="tier2", tier1_declined=True)
        )

        tier1 = next(t for t in metrics.tier_escalation() if t.tier == "tier1")

        assert tier1.reached == 1
        assert tier1.escalated == 1

    def test_model_versions_report_each_version_stamped_on_finished_items(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        a, b, c = store.claim_pending(3)
        store.record_result(_result(a, source="tier2"))
        store.record_result(
            replace(_result(b, source="tier1"), model_versions={"tier1": "stub-1b"})
        )
        store.record_result(
            replace(
                _result(c, source="intake_rule", category="servicios"),
                model_versions={"intake_rule": "v2"},
                intake_rule="comision",
            )
        )

        rows = {(r.component, r.version): r.items for r in metrics.model_versions()}

        assert rows == {
            ("tier1", "stub-1"): 1,
            ("tier1", "stub-1b"): 1,
            ("tier2", "stub-2"): 1,
            ("intake_rule", "v2"): 1,
        }
        assert [r.component for r in metrics.model_versions()][-1] == "intake_rule"
        assert metrics.model_versions(since=_later()) == []

    def test_model_versions_list_the_most_recently_seen_version_of_a_tier_first(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(2))
        before, after = store.claim_pending(2)
        store.record_result(
            replace(_result(before, source="tier1"), model_versions={"tier1": "stub-1"})
        )
        store.record_result(
            replace(_result(after, source="tier1"), model_versions={"tier1": "stub-1b"})
        )

        assert [r.version for r in metrics.model_versions()] == ["stub-1b", "stub-1"]

    def test_model_versions_ignore_an_item_with_no_decision_yet(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(1))
        store.claim_pending(1)

        assert metrics.model_versions() == []

    def test_reviews_count_reviewed_items_and_the_ones_already_harvested(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        claimed = store.claim_pending(3)
        for item in claimed:
            store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        for item in claimed[:2]:
            store.record_review(
                item.invoice_id, item.line_no, category="bebidas", by="a@example.org", at=_now()
            )
        [first] = [
            r for r in store.pending_reviews(10) if r.item.invoice_id == claimed[0].invoice_id
        ]
        store.record_examples([first], source="review", taxonomy_version="v1")

        assert metrics.reviews() == ReviewCount(reviewed=2, harvested=1)
        assert metrics.reviews(since=_later()) == ReviewCount(reviewed=0, harvested=0)

    def test_an_out_of_scope_review_counts_as_reviewed_and_never_as_harvested(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        store.record_review(
            item.invoice_id,
            item.line_no,
            out_of_scope_reason=REVIEWER_OUT_OF_SCOPE,
            by="a@example.org",
            at=_now(),
        )

        assert metrics.reviews() == ReviewCount(reviewed=1, harvested=0)

    def test_throughput_counts_items_per_utc_hour_and_source(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(4))
        claimed = store.claim_pending(4)
        store.record_result(_result(claimed[0], source="tier1"))
        store.record_result(_result(claimed[1], source="tier1"))
        store.record_result(_result(claimed[2], source="cache"))
        store.record_result(
            _result(claimed[3], state=ItemState.AWAITING_TIER3, category=None, source=None)
        )

        points = metrics.throughput()

        assert {(p.source, p.items) for p in points} == {("cache", 1), ("tier1", 2)}
        for p in points:
            assert p.hour.utcoffset() == timedelta(0)
            assert (p.hour.minute, p.hour.second, p.hour.microsecond) == (0, 0, 0)
            assert _now() - timedelta(hours=1) <= p.hour <= _now()
        assert metrics.throughput(since=_later()) == []

    def test_recent_failures_list_only_failed_items_newest_first(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(3))
        first, done, last = store.claim_pending(3)
        store.record_result(
            replace(
                _result(last, state=ItemState.FAILED, category=None, source=None),
                error="ValueError: older",
            )
        )
        store.record_result(_result(done, state=ItemState.DONE))
        store.record_result(
            replace(
                _result(first, state=ItemState.FAILED, category=None, source=None),
                error="ValueError: newer",
            )
        )

        failures = metrics.recent_failures(10)

        assert [f.invoice_id for f in failures] == [first.invoice_id, last.invoice_id]
        assert [f.error for f in failures] == ["ValueError: newer", "ValueError: older"]
        assert failures[0].description == first.description
        assert [f.invoice_id for f in metrics.recent_failures(1)] == [first.invoice_id]
        assert metrics.recent_failures(0) == []

    def test_a_janitor_failure_is_ordered_by_its_arrival_against_a_recorded_one(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item("INV-B", 1)])
        [recorded] = store.claim_pending(1)
        store.record_result(
            replace(
                _result(recorded, state=ItemState.FAILED, category=None, source=None), error="boom"
            )
        )
        store.insert_items([_item("INV-A", 1)])
        [stuck] = store.claim_pending(1)
        assert store.requeue(stuck, max_retries=0) is ItemState.FAILED

        assert [f.invoice_id for f in metrics.recent_failures(10)] == ["INV-A", "INV-B"]

    def test_recent_failures_include_an_item_the_janitor_gave_up_on(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        assert store.requeue(item, max_retries=0) is ItemState.FAILED

        [failure] = metrics.recent_failures(10)

        assert failure.invoice_id == item.invoice_id
        assert failure.error is None
        assert failure.finalized_at is None
        assert failure.arrived_at is not None

    def test_band_outcomes_group_by_band_and_state(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(2))
        claimed = store.claim_pending(2)
        store.record_result(_result(claimed[0], state=ItemState.DONE, band="low"))
        store.record_result(
            _result(
                claimed[1],
                state=ItemState.AWAITING_TIER3,
                category=None,
                source=None,
                band="critical",
            )
        )

        outcomes = {(o.band_id, o.state): o.items for o in metrics.band_outcomes()}

        assert outcomes[("low", "DONE")] == 1
        assert outcomes[("critical", "AWAITING_TIER3")] == 1

    def test_states_counts_every_item_not_only_finished_ones(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items(_items(4))
        claimed = store.claim_pending(2)
        store.record_result(_result(claimed[0], state=ItemState.DONE, source="tier1"))

        counts = {row.state: row.items for row in metrics.states()}

        assert counts == {"DONE": 1, "PROCESSING": 1, "PENDING": 2}
        assert sum(row.items for row in metrics.funnel()) == 1

    def test_a_tier_that_ran_in_an_earlier_attempt_still_counts_as_reached(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            _result(
                item, state=ItemState.AWAITING_TIER3, category=None, source=None, tier2="lacteos"
            )
        )

        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        assert store.requeue(stalled, max_retries=3) is ItemState.PENDING
        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.DONE, source="tier1"))

        reached = {row.tier: row.reached for row in metrics.tier_escalation()}

        assert reached.get("tier2") == 1, (
            "tier 2 ran in the first attempt; restricting to the latest attempt loses it"
        )
        assert reached.get("tier1") == 2, "tier 1 ran in both attempts, and a retry counts again"

    def test_escalation_counts_where_the_tier_decided(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_result(
            _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None)
        )
        self.backdate_predictions(store, item, timedelta(days=8))
        [deferred] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        store.record_result(
            replace(
                _result(deferred, state=ItemState.DONE, source="tier3"),
                tier_predictions={"tier3": [Prediction("alimentos", 0.7)]},
            )
        )
        week_two = utc_hour(_now()) + timedelta(hours=1) - timedelta(days=7)
        week_one = week_two - timedelta(days=7)

        assert metrics.tier_escalation(week_one, week_two) == [
            TierEscalation(tier="tier1", reached=1, escalated=1)
        ], "tier 1 passed the item on in week one, whatever tier 3 did after"
        assert metrics.tier_escalation(week_two, None) == [
            TierEscalation(tier="tier3", reached=1, escalated=0)
        ]

    def test_an_item_ending_low_confidence_counts_its_last_tier_as_escalated(self) -> None:
        metrics, store, _ = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_result(
            replace(
                _result(item, state=ItemState.LOW_CONFIDENCE, category=None, source=None),
                final_source="low_confidence",
                tier_predictions={"tier1": [Prediction("alimentos", 0.3)]},
            )
        )

        assert metrics.tier_escalation() == [TierEscalation(tier="tier1", reached=1, escalated=1)]
