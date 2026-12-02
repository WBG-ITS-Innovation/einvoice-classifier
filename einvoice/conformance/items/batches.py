from __future__ import annotations

import dataclasses
from datetime import timedelta
from typing import Any

import pytest

from einvoice.conformance._fixtures import _item, _items, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import Item, ItemState, Prediction


def _history(store: Any, item: Item) -> list[tuple[str, int, str]]:
    return sorted(
        (p["tier"], p["attempt"], p["predictions"][0].category if p["predictions"] else "")
        for p in store.predictions(item.invoice_id, item.line_no)
    )


def _decision(store: Any, item: Item) -> tuple[Any, ...]:
    stored = store.get_result(item.invoice_id, item.line_no)
    return (
        stored.state,
        stored.final_category,
        stored.final_source,
        stored.thresholds.band_id,
        stored.model_versions,
        stored.tier_predictions,
    )


class ItemStoreBatchContract(ItemStoreContractBase):
    def test_a_batch_leaves_the_store_as_recording_each_result_does(self) -> None:
        one_by_one, batched = self.make_store(), self.make_store()
        items = _items(4)
        for store in (one_by_one, batched):
            store.insert_items(items[:3])
            store.claim_pending(3)
        results = [
            _result(items[0]),
            _result(items[1], state=ItemState.AWAITING_TIER3, category=None, source=None),
            _result(items[2], source="tier2", category="bebidas", tier2="bebidas"),
            _result(items[3], category="carnes"),
        ]

        for result in results:
            one_by_one.record_result(result)
        batched.record_results(results)

        for item in items:
            assert _decision(batched, item) == _decision(one_by_one, item), item.invoice_id
            assert _history(batched, item) == _history(one_by_one, item), item.invoice_id

    def test_a_batch_records_an_item_the_store_never_saw_beside_known_ones(self) -> None:
        store = self.make_store()
        known, unseen = _item(invoice_id="INV-known"), _item(invoice_id="INV-unseen")
        store.insert_items([known])
        [claimed] = store.claim_pending(1)

        store.record_results([_result(claimed), _result(unseen, category="bebidas")])

        assert store.get_result("INV-known", 1).final_category == "alimentos"
        stored = store.get_result("INV-unseen", 1)
        assert stored.final_category == "bebidas"
        assert stored.thresholds.band_id == "standard"
        assert _history(store, unseen) == [("tier1", 1, "bebidas")]

    def test_an_item_twice_in_a_batch_ends_as_its_later_result_with_its_first_predictions(
        self,
    ) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)

        store.record_results(
            [_result(item, category="alimentos"), _result(item, category="bebidas")]
        )

        assert store.get_result(item.invoice_id, item.line_no).final_category == "bebidas"
        assert _history(store, item) == [("tier1", 1, "alimentos")]

    def test_a_batch_after_a_requeue_records_the_next_attempt(self) -> None:
        store = self.make_store()
        first, second = _items(2)
        store.insert_items([first, second])
        claimed = store.claim_pending(2)
        store.record_results(
            [_result(i, state=ItemState.AWAITING_TIER3, category="alimentos") for i in claimed]
        )
        for stalled in store.claim_pending(2, states=[ItemState.AWAITING_TIER3]):
            assert store.requeue(stalled, max_retries=3) is ItemState.PENDING

        store.record_results([_result(i, category="bebidas") for i in store.claim_pending(2)])

        for item in (first, second):
            assert _history(store, item) == [("tier1", 1, "alimentos"), ("tier1", 2, "bebidas")]
            assert store.get_result(item.invoice_id, item.line_no).final_category == "bebidas"

    def test_recording_a_batch_again_appends_no_predictions(self) -> None:
        store = self.make_store()
        store.insert_items(_items(3))
        results = [_result(i, tier2="lacteos") for i in store.claim_pending(3)]

        store.record_results(results)
        store.record_results(results)

        for result in results:
            assert len(store.predictions(result.item.invoice_id, 1)) == 2

    def test_a_batch_holding_a_result_record_result_refuses_writes_nothing(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        good, bad = store.claim_pending(2)
        refused = dataclasses.replace(_result(bad), out_of_scope_reason="not_goods_or_services")

        with pytest.raises(ValueError, match="an out-of-scope reason belongs"):
            store.record_results([_result(good), refused])

        assert store.get_result(good.invoice_id, good.line_no) is None
        assert store.predictions(good.invoice_id, good.line_no) == []
        stuck = {i.invoice_id for i in store.find_stuck(timedelta(seconds=-1))}
        assert stuck == {good.invoice_id, bad.invoice_id}

    def test_an_empty_batch_records_nothing(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])

        store.record_results([])

        assert store.has_pending()

    def test_a_batch_keeps_the_first_decision_s_timestamp(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        [item] = store.claim_pending(1)
        store.record_results([_result(item, state=ItemState.AWAITING_TIER3, category=None)])
        first = store.get_result(item.invoice_id, item.line_no).finalized_at

        [again] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        tier3 = dataclasses.replace(
            _result(again, source="tier3"), tier_predictions={"tier3": [Prediction("x", 0.7)]}
        )
        store.record_results([tier3])

        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.final_source == "tier3"
        assert stored.finalized_at == first
