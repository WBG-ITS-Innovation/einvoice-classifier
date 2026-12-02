from __future__ import annotations

from dataclasses import replace
from typing import Any

from einvoice.conformance._fixtures import _item, _later, _much_later, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import ClassificationResult, Item, ItemState, Prediction, Resettlement
from thresholds.schema import Thresholds

_NEW = Thresholds(0.7, 0.6, 0.4, "standard", "v2")


def _deferred(item: Item) -> ClassificationResult:
    return replace(
        _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None),
        tier_predictions={"tier1": [Prediction("alimentos", 0.3)]},
        model_versions={"tier1": "stub-1"},
    )


def _held(item: Item, tier3: list[Prediction], *, version: str = "stub-3") -> ClassificationResult:
    return replace(
        _result(item, state=ItemState.LOW_CONFIDENCE, category=None, source="low_confidence"),
        final_confidence=None,
        tier_predictions={"tier3": tier3},
        model_versions={"tier1": "stub-1", "tier3": version},
    )


def _hold(store: Any, item: Item, tier3: list[Prediction] | None = None) -> None:
    store.insert_items([item])
    [claimed] = [i for i in store.claim_pending(10) if i.invoice_id == item.invoice_id]
    store.record_result(_deferred(claimed))
    [claimed] = [
        i
        for i in store.claim_pending(10, states=[ItemState.AWAITING_TIER3])
        if i.invoice_id == item.invoice_id
    ]
    store.record_result(_held(claimed, tier3 or [Prediction("bebidas", 0.45)]))


def _change(item: Item, category: str = "bebidas", confidence: float = 0.45) -> Resettlement:
    return Resettlement(
        invoice_id=item.invoice_id,
        line_no=item.line_no,
        category=category,
        confidence=confidence,
        source="tier3",
        thresholds=_NEW,
    )


def _ref(item: Item) -> tuple[str, int]:
    return (item.invoice_id, item.line_no)


class ItemStoreReapplyContract(ItemStoreContractBase):
    def test_held_offers_unreviewed_low_confidence_items_only(self) -> None:
        store = self.make_store()
        held, reviewed, done = (_item(invoice_id=f"INV-{n}") for n in ("held", "rev", "done"))
        _hold(store, held)
        _hold(store, reviewed)
        store.record_review(*_ref(reviewed), category="bebidas", by="a@example.org", at=_later())
        store.insert_items([done])
        [claimed] = store.claim_pending(1)
        store.record_result(_result(claimed))

        batch = store.held_low_confidence(10)

        assert [_ref(h.item) for h in batch.items] == [_ref(held)]

    def test_a_ruled_out_of_scope_item_is_not_held(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        store.record_review(
            *_ref(item),
            out_of_scope_reason="not_goods_or_services",
            by="a@example.org",
            at=_later(),
        )

        assert list(store.held_low_confidence(10).items) == []

    def test_held_carries_predictions_versions_and_the_bar_it_was_held_to(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item, [Prediction("bebidas", 0.45), Prediction("alimentos", 0.2)])

        [held] = store.held_low_confidence(10).items

        assert held.item.line_value == item.line_value
        assert held.tier_predictions == {
            "tier1": [Prediction("alimentos", 0.3)],
            "tier3": [Prediction("bebidas", 0.45), Prediction("alimentos", 0.2)],
        }
        assert held.model_versions == {"tier1": "stub-1", "tier3": "stub-3"}
        assert held.thresholds == Thresholds(0.7, 0.6, 0.5, "standard", "v1")

    def test_held_reads_each_tier_from_its_own_latest_attempt(self) -> None:
        store = self.make_store()
        item = _item()
        store.insert_items([item])
        [claimed] = store.claim_pending(1)
        store.record_result(_deferred(claimed))
        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        store.requeue(claimed, max_retries=3)
        [claimed] = store.claim_pending(1)
        store.record_result(_held(claimed, [Prediction("bebidas", 0.45)], version="stub-3b"))

        [held] = store.held_low_confidence(10).items

        assert held.tier_predictions.get("tier1") == [Prediction("alimentos", 0.3)], (
            "a tier that ran in an earlier attempt was dropped"
        )
        assert held.tier_predictions["tier3"] == [Prediction("bebidas", 0.45)]
        assert held.model_versions == {"tier1": "stub-1", "tier3": "stub-3b"}

    def test_paging_by_cursor_offers_every_held_item_exactly_once(self) -> None:
        store = self.make_store()
        items = [_item(invoice_id=f"INV-{n}") for n in range(7)]
        for item in items:
            _hold(store, item)

        seen: list[tuple[str, int]] = []
        after = None
        while True:
            batch = store.held_low_confidence(3, after=after)
            if not batch.items:
                assert batch.cursor is None
                break
            seen.extend(_ref(h.item) for h in batch.items)
            after = batch.cursor

        assert sorted(seen) == sorted(_ref(i) for i in items)
        assert len(seen) == len(items)

    def test_resettle_accepts_the_stored_answer(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        before = store.get_result(*_ref(item))

        assert store.resettle([_change(item)]) == [_ref(item)]

        after = store.get_result(*_ref(item))
        assert after.state is ItemState.DONE
        assert after.final_category == "bebidas"
        assert after.final_confidence == 0.45
        assert after.final_source == "tier3"
        assert after.thresholds == _NEW
        assert after.finalized_at > before.finalized_at
        assert after.model_versions.get("tier3") == "stub-3"
        assert list(store.held_low_confidence(10).items) == []

    def test_a_resettled_item_is_owed_a_sink_again(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        store.mark_exported([_ref(item)], at=_later(), offered=[ItemState.LOW_CONFIDENCE])
        assert list(store.unexported(10).results) == []

        store.resettle([_change(item)])

        [owed] = store.unexported(10).results
        assert owed.state is ItemState.DONE
        assert owed.final_category == "bebidas"

    def test_resettle_skips_an_item_that_moved_on(self) -> None:
        store = self.make_store()
        reviewed, gone = _item(invoice_id="INV-rev"), _item(invoice_id="INV-gone")
        _hold(store, reviewed)
        store.record_review(*_ref(reviewed), category="alimentos", by="a@example.org", at=_later())

        assert store.resettle([_change(reviewed), _change(gone)]) == []
        result = store.get_result(*_ref(reviewed))
        assert result.state is ItemState.REVIEWED
        assert result.review.category == "alimentos"

    def test_resettling_twice_moves_an_item_once(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)

        assert store.resettle([_change(item)]) == [_ref(item)]
        assert store.resettle([_change(item, category="alimentos")]) == []
        assert store.get_result(*_ref(item)).final_category == "bebidas"

    def test_a_mark_for_a_state_the_item_has_left_leaves_it_owed(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        [offered] = store.unexported(10).results
        assert offered.state is ItemState.LOW_CONFIDENCE

        store.resettle([_change(item)])
        marked = store.mark_exported([_ref(item)], at=_much_later(), offered=[offered.state])

        assert marked == 0, "a mark for a state the item has left withheld its new answer"
        owed = store.unexported(10).results
        assert [r.state for r in owed] == [ItemState.DONE]

    def test_a_review_between_the_read_and_the_mark_stays_owed(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        [offered] = store.unexported(10).results

        store.record_review(*_ref(item), category="bebidas", by="a@example.org", at=_later())
        store.mark_exported([_ref(item)], at=_much_later(), offered=[offered.state])

        owed = store.unexported(10).results
        assert [r.state for r in owed] == [ItemState.REVIEWED], (
            "a review landing between the export's read and its mark was never published"
        )

    def test_a_mark_for_the_state_the_item_still_has_marks_it(self) -> None:
        store = self.make_store()
        item = _item()
        _hold(store, item)
        [offered] = store.unexported(10).results

        assert store.mark_exported([_ref(item)], at=_later(), offered=[offered.state]) == 1
        assert list(store.unexported(10).results) == []
