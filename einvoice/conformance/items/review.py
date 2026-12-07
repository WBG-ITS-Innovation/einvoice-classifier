from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from einvoice.conformance._fixtures import _item, _items, _later, _much_later, _now, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import REVIEWER_OUT_OF_SCOPE, Item, ItemState, Prediction


class ItemStoreReviewContract(ItemStoreContractBase):
    def test_record_review_refuses_an_item_not_awaiting_review(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.DONE, category="alimentos"))

        accepted = store.record_review(
            claimed[0].invoice_id,
            claimed[0].line_no,
            category="bebidas",
            by="analyst@example.org",
            at=_later(),
        )

        assert accepted is False
        stored = store.get_result(claimed[0].invoice_id, claimed[0].line_no)
        assert stored.state is ItemState.DONE
        assert stored.final_category == "alimentos"

    def test_get_result_reflects_a_successful_review(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        claimed = store.claim_pending(1)
        store.record_result(
            _result(claimed[0], state=ItemState.LOW_CONFIDENCE, category="alimentos")
        )

        accepted = store.record_review(
            claimed[0].invoice_id,
            claimed[0].line_no,
            category="bebidas",
            by="analyst@example.org",
            at=_later(),
            note="mislabelled",
        )
        assert accepted is True

        stored = store.get_result(claimed[0].invoice_id, claimed[0].line_no)
        assert stored.state is ItemState.REVIEWED
        assert stored.review.category == "bebidas"
        assert stored.review.by == "analyst@example.org"

    def test_record_review_refuses_an_item_that_was_never_inserted(self) -> None:
        store = self.make_store()

        accepted = store.record_review(
            "never-inserted",
            1,
            category="bebidas",
            by="analyst@example.org",
            at=_later(),
        )

        assert accepted is False
        assert store.get_result("never-inserted", 1) is None

    def _out_of_scope(self, store: Any) -> Any:
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_result(
            replace(
                _result(item, state=ItemState.OUT_OF_SCOPE, category=None, source="intake_rule"),
                model_versions={"intake_rule": "v2"},
                out_of_scope_reason="not_goods_or_services",
                intake_rule="early-payment-discount-template",
            )
        )
        return item

    def test_an_intake_result_keeps_its_reason_rule_and_lineage(self) -> None:
        store = self.make_store()
        item = self._out_of_scope(store)

        stored = store.get_result(item.invoice_id, item.line_no)
        [offered] = store.unexported(10).results

        for result in (stored, offered):
            assert result.state is ItemState.OUT_OF_SCOPE
            assert result.final_category is None
            assert result.out_of_scope_reason == "not_goods_or_services"
            assert result.intake_rule == "early-payment-discount-template"
            assert result.model_versions == {"intake_rule": "v2"}

    @pytest.mark.parametrize(
        "state, reason",
        [(ItemState.OUT_OF_SCOPE, None), (ItemState.DONE, "not_goods_or_services")],
    )
    def test_a_reason_and_the_out_of_scope_state_are_recorded_together_or_not_at_all(
        self, state: ItemState, reason: str | None
    ) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)

        with pytest.raises(
            ValueError, match="an out-of-scope reason belongs to an OUT_OF_SCOPE result"
        ):
            store.record_result(replace(_result(item, state=state), out_of_scope_reason=reason))

        assert store.get_result(item.invoice_id, item.line_no) is None

    def test_a_category_intake_result_keeps_its_rule_and_lineage(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_result(
            replace(
                _result(item, source="intake_rule"),
                model_versions={"intake_rule": "v2"},
                intake_rule="comision",
            )
        )

        stored = store.get_result(item.invoice_id, item.line_no)
        [offered] = store.unexported(10).results

        for result in (stored, offered):
            assert result.state is ItemState.DONE
            assert result.out_of_scope_reason is None
            assert result.intake_rule == "comision"
            assert result.model_versions == {"intake_rule": "v2"}

    def test_an_out_of_scope_item_can_be_reviewed_and_keeps_its_reason(self) -> None:
        store = self.make_store()
        item = self._out_of_scope(store)

        accepted = store.record_review(
            item.invoice_id,
            item.line_no,
            category="bebidas",
            by="analyst@example.org",
            at=_later(),
        )

        assert accepted is True
        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.state is ItemState.REVIEWED
        assert stored.review.category == "bebidas"
        assert stored.out_of_scope_reason == "not_goods_or_services"
        assert [r.item.invoice_id for r in store.pending_reviews(10)] == [item.invoice_id]

    def _ruled_out_of_scope(
        self, store: Any, *, exported_at: datetime | None = None
    ) -> tuple[str, int]:
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE, category="alimentos"))
        ref = (item.invoice_id, item.line_no)
        if exported_at is not None:
            store.mark_exported([ref], at=exported_at)
        accepted = store.record_review(
            *ref,
            out_of_scope_reason=REVIEWER_OUT_OF_SCOPE,
            by="analyst@example.org",
            at=_much_later(),
            note="a payment, not a purchase",
        )
        assert accepted is True
        return ref

    def test_an_out_of_scope_review_ends_the_item_out_of_scope(self) -> None:
        store = self.make_store()
        ref = self._ruled_out_of_scope(store)

        stored = store.get_result(*ref)

        assert stored.state is ItemState.OUT_OF_SCOPE
        assert stored.review.category is None
        assert stored.review.out_of_scope_reason == REVIEWER_OUT_OF_SCOPE
        assert stored.review.by == "analyst@example.org"
        assert stored.review.note == "a payment, not a purchase"
        assert stored.final_category == "alimentos"
        assert stored.out_of_scope_reason is None

    def test_an_out_of_scope_review_is_never_offered_to_harvest(self) -> None:
        store = self.make_store()
        ref = self._ruled_out_of_scope(store)

        assert list(store.pending_reviews(10)) == []
        assert store.has_pending_reviews() is False
        assert (
            store.record_examples([store.get_result(*ref)], source="review", taxonomy_version="v1")
            == 0
        )
        assert store.example_count() == 0

    def test_an_out_of_scope_review_is_republished(self) -> None:
        store = self.make_store()
        ref = self._ruled_out_of_scope(store, exported_at=_later())

        [offered] = store.unexported(10).results

        assert (offered.item.invoice_id, offered.item.line_no) == ref
        assert offered.state is ItemState.OUT_OF_SCOPE
        assert offered.review.out_of_scope_reason == REVIEWER_OUT_OF_SCOPE
        assert offered.final_category == "alimentos"

    def test_an_out_of_scope_review_can_still_be_corrected_to_a_category(self) -> None:
        store = self.make_store()
        ref = self._ruled_out_of_scope(store)

        accepted = store.record_review(
            *ref,
            category="bebidas",
            by="lead@example.org",
            at=_much_later() + timedelta(hours=1),
        )

        assert accepted is True
        stored = store.get_result(*ref)
        assert stored.state is ItemState.REVIEWED
        assert stored.review.category == "bebidas"
        assert stored.review.out_of_scope_reason is None
        assert stored.out_of_scope_reason is None
        assert [(r.item.invoice_id, r.item.line_no) for r in store.pending_reviews(10)] == [ref]

    @pytest.mark.parametrize("state", [ItemState.OUT_OF_SCOPE, ItemState.DONE])
    def test_only_a_low_confidence_item_can_be_ruled_out_of_scope(self, state: ItemState) -> None:
        store = self.make_store()
        if state is ItemState.OUT_OF_SCOPE:
            item = self._out_of_scope(store)
        else:
            store.insert_items([_item()])
            [item] = store.claim_pending(1)
            store.record_result(_result(item, state=state, category="alimentos"))

        accepted = store.record_review(
            item.invoice_id,
            item.line_no,
            out_of_scope_reason="insufficient_information",
            by="analyst@example.org",
            at=_later(),
        )

        assert accepted is False
        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.state is state
        assert stored.review is None

    @pytest.mark.parametrize(
        "decision",
        [{}, {"category": "bebidas", "out_of_scope_reason": REVIEWER_OUT_OF_SCOPE}],
    )
    def test_a_review_records_exactly_one_decision(self, decision: dict[str, str]) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))

        with pytest.raises(ValueError, match="exactly one"):
            store.record_review(
                item.invoice_id,
                item.line_no,
                **decision,
                by="analyst@example.org",
                at=_later(),
            )

        assert store.get_result(item.invoice_id, item.line_no).review is None

    def _reviewed(self, store: Any, category: str = "bebidas") -> tuple[str, int]:
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE, category="alimentos"))
        store.record_review(
            item.invoice_id, item.line_no, category=category, by="a@example.org", at=_later()
        )
        return (item.invoice_id, item.line_no)

    def test_pending_reviews_offers_reviewed_items_not_yet_recorded(self) -> None:
        store = self.make_store()
        ref = self._reviewed(store)
        offered = store.pending_reviews(10)
        assert [(r.item.invoice_id, r.item.line_no) for r in offered] == [ref]

    def test_pending_reviews_ignores_an_item_no_one_reviewed(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        assert list(store.pending_reviews(10)) == []

    def test_recording_an_example_withdraws_it_from_pending(self) -> None:
        store = self.make_store()
        self._reviewed(store)
        offered = store.pending_reviews(10)
        assert store.record_examples(offered, source="review", taxonomy_version="v1") == 1
        assert list(store.pending_reviews(10)) == []

    def test_recording_the_same_example_twice_adds_one_row(self) -> None:
        store = self.make_store()
        self._reviewed(store)
        offered = store.pending_reviews(10)
        store.record_examples(offered, source="review", taxonomy_version="v1")
        store.record_examples(offered, source="review", taxonomy_version="v1")
        assert store.example_count() == 1

    def test_an_example_records_the_human_category_not_the_pipeline_answer(self) -> None:
        store = self.make_store()
        self._reviewed(store, category="bebidas")
        store.record_examples(store.pending_reviews(10), source="review", taxonomy_version="v1")
        assert store.example_categories() == ["bebidas"]

    def test_record_examples_stamps_the_taxonomy_version_it_is_given(self) -> None:
        store = self.make_store()
        self._reviewed(store)
        store.record_examples(store.pending_reviews(10), source="review", taxonomy_version="v2")
        assert store.example_taxonomy_versions() == ["v2"]

    def test_pending_reviews_offers_oldest_reviewed_first(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        for item in claimed.values():
            store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        store.record_review(
            claimed["INV-1"].invoice_id,
            claimed["INV-1"].line_no,
            category="bebidas",
            by="a@example.org",
            at=_now(),
        )
        store.record_review(
            claimed["INV-0"].invoice_id,
            claimed["INV-0"].line_no,
            category="bebidas",
            by="a@example.org",
            at=_later(),
        )

        offered = [r.item.invoice_id for r in store.pending_reviews(10)]
        assert offered == ["INV-1", "INV-0"]

    def _awaiting_review(
        self,
        store: Any,
        values: Sequence[str | None],
        *,
        band: str = "standard",
        states: Mapping[int, ItemState] | None = None,
    ) -> list[Item]:
        items = [
            _item(invoice_id=f"INV-{i}", line_no=1, value=value) for i, value in enumerate(values)
        ]
        store.insert_items(items)
        claimed = {i.invoice_id: i for i in store.claim_pending(len(items))}
        for index, item in enumerate(items):
            state = (states or {}).get(index, ItemState.LOW_CONFIDENCE)
            store.record_result(_result(claimed[item.invoice_id], state=state, band=band))
        return items

    def test_review_queue_offers_low_confidence_highest_value_first_unvalued_before_all(
        self,
    ) -> None:
        store = self.make_store()
        self._awaiting_review(
            store,
            ["100", None, "900", "500", "700"],
            states={3: ItemState.DONE},
        )

        offered = [r.item.invoice_id for r in store.review_queue(10)]

        assert offered == ["INV-1", "INV-2", "INV-4", "INV-0"]

    def test_review_queue_stops_at_its_limit(self) -> None:
        store = self.make_store()
        self._awaiting_review(store, ["100", "900", "500"])

        assert [r.item.invoice_id for r in store.review_queue(2)] == ["INV-1", "INV-2"]

    def test_review_queue_keeps_only_the_bands_asked_for(self) -> None:
        store = self.make_store()
        self._awaiting_review(store, ["100", "200"], band="standard")
        store.insert_items([_item(invoice_id="INV-high", value="50")])
        [high] = store.claim_pending(1)
        store.record_result(_result(high, state=ItemState.LOW_CONFIDENCE, band="high"))

        assert [r.item.invoice_id for r in store.review_queue(10, bands=["high"])] == ["INV-high"]
        assert len(store.review_queue(10, bands=["high", "standard"])) == 3
        assert store.review_queue(10, bands=["other"]) == []
        assert store.review_queue(10, bands=[]) == []

    def test_review_queue_carries_the_line_and_its_tier_predictions(self) -> None:
        store = self.make_store()
        store.insert_items([_item(value="250", description="tornillo de prueba")])
        [item] = store.claim_pending(1)
        store.record_result(
            _result(item, state=ItemState.LOW_CONFIDENCE, source="tier3", category="bebidas")
        )

        [offered] = store.review_queue(10)

        assert offered.item.description == "tornillo de prueba"
        assert offered.item.line_value == Decimal("250")
        assert offered.item.currency == "XTS"
        assert offered.thresholds.band_id == "standard"
        assert offered.tier_predictions == {
            "tier1": [Prediction("bebidas", 0.9)],
            "tier2": [Prediction("bebidas", 0.8)],
            "tier3": [Prediction("bebidas", 0.7)],
        }

    def test_review_queue_drops_a_line_once_it_is_decided(self) -> None:
        store = self.make_store()
        self._awaiting_review(store, ["100", "200"])
        store.record_review("INV-1", 1, category="bebidas", by="a@example.org", at=_later())
        store.record_review(
            "INV-0", 1, out_of_scope_reason=REVIEWER_OUT_OF_SCOPE, by="a@example.org", at=_later()
        )

        assert store.review_queue(10) == []

    def test_has_pending_reviews_follows_the_harvest_queue(self) -> None:
        store = self.make_store()
        assert store.has_pending_reviews() is False
        self._reviewed(store)
        assert store.has_pending_reviews() is True
        [offered] = store.pending_reviews(1)
        store.record_examples([offered], source="review", taxonomy_version="v1")
        assert store.has_pending_reviews() is False
