from __future__ import annotations

from datetime import timedelta

from einvoice.conformance._fixtures import _item, _items, _later, _much_later, _now, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import ItemState


class ItemStoreOutputContract(ItemStoreContractBase):
    def test_unexported_offers_finished_items_only(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = store.claim_pending(2)
        store.record_result(_result(claimed[0], state=ItemState.DONE))
        offered = {(r.item.invoice_id, r.item.line_no) for r in store.unexported(10).results}
        assert offered == {(claimed[0].invoice_id, claimed[0].line_no)}

    def test_unexported_clears_tier_predictions(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.DONE, source="tier1"))
        [result] = store.unexported(10).results
        assert result.tier_predictions == {}

    def test_marking_an_item_exported_withdraws_it(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.DONE))
        ref = (claimed[0].invoice_id, claimed[0].line_no)
        assert store.mark_exported([ref], at=_later()) == 1
        assert list(store.unexported(10).results) == []

    def test_a_review_after_an_export_re_offers_the_item(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.LOW_CONFIDENCE))
        ref = (claimed[0].invoice_id, claimed[0].line_no)
        store.mark_exported([ref], at=_later())
        assert list(store.unexported(10).results) == []

        store.record_review(
            *ref, category="bebidas", by="analyst@example.org", at=_much_later(), note=None
        )
        assert [(r.item.invoice_id, r.item.line_no) for r in store.unexported(10).results] == [ref]

    def test_an_export_marker_earlier_than_finalization_still_withdraws_the_item(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.DONE))
        ref = (claimed[0].invoice_id, claimed[0].line_no)

        assert store.mark_exported([ref], at=_now() - timedelta(hours=1)) == 1
        assert list(store.unexported(10).results) == []

    def test_an_unexported_item_carries_its_review(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(
            _result(claimed[0], state=ItemState.LOW_CONFIDENCE, category="alimentos")
        )
        store.record_review(
            claimed[0].invoice_id,
            claimed[0].line_no,
            category="bebidas",
            by="analyst@example.org",
            at=_later(),
            note="mislabelled",
        )
        [result] = store.unexported(10).results
        assert result.state is ItemState.REVIEWED
        assert result.review.category == "bebidas"
        assert result.review.by == "analyst@example.org"
        assert result.final_category == "alimentos"

    def test_unexported_honours_its_limit(self) -> None:
        store = self.make_store()
        store.insert_items(_items(5))
        for item in store.claim_pending(5):
            store.record_result(_result(item, state=ItemState.DONE))
        assert len(list(store.unexported(2).results)) == 2

    def test_unexported_with_a_zero_limit_returns_nothing(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.DONE))
        assert list(store.unexported(0).results) == []

    def test_unexported_offers_oldest_finalized_first(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        store.record_result(_result(claimed["INV-1"], state=ItemState.DONE))
        store.record_result(_result(claimed["INV-0"], state=ItemState.DONE))

        offered = [r.item.invoice_id for r in store.unexported(10).results]
        assert offered == ["INV-1", "INV-0"]

    def test_has_unexported_follows_the_export_queue(self) -> None:
        store = self.make_store()
        assert store.has_unexported() is False
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.DONE, category="alimentos"))
        assert store.has_unexported() is True
        [offered] = store.unexported(1).results
        store.mark_exported([(offered.item.invoice_id, offered.item.line_no)], at=_later())
        assert store.has_unexported() is False

    def test_has_unexported_ignores_unfinished_work(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        store.claim_pending(1)
        assert store.has_unexported() is False

    def test_unexported_resumes_after_the_cursor(self) -> None:
        store = self.make_store()
        store.insert_items(_items(5))
        for item in store.claim_pending(5):
            store.record_result(_result(item, state=ItemState.DONE))

        seen: list[tuple[str, int]] = []
        sizes = []
        after = None
        for _ in range(3):
            batch = store.unexported(2, after=after)
            sizes.append(len(batch.results))
            seen.extend((r.item.invoice_id, r.item.line_no) for r in batch.results)
            after = batch.cursor
        assert sizes == [2, 2, 1]
        assert len(set(seen)) == 5

    def test_the_cursor_names_the_last_never_exported_item_returned(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        for item in store.claim_pending(2):
            store.record_result(_result(item, state=ItemState.DONE))
        batch = store.unexported(10)
        assert batch.cursor is not None
        assert batch.cursor[0] == batch.results[-1].finalized_at
        assert store.unexported(10, after=batch.cursor).results == []

    def test_a_batch_with_nothing_owed_carries_no_cursor(self) -> None:
        store = self.make_store()
        batch = store.unexported(10)
        assert batch.results == []
        assert batch.cursor is None

    def test_an_item_finalized_behind_the_cursor_is_found_by_a_cursorless_read(self) -> None:
        store = self.make_store()
        store.insert_items(_items(3))
        claimed = {i.invoice_id: i for i in store.claim_pending(3)}
        escalated = claimed["INV-0"]
        store.record_result(_result(escalated, state=ItemState.AWAITING_TIER3))
        store.record_result(_result(claimed["INV-1"], state=ItemState.DONE))
        store.record_result(_result(claimed["INV-2"], state=ItemState.DONE))

        first = store.unexported(10)
        assert [r.item.invoice_id for r in first.results] == ["INV-1", "INV-2"]
        store.mark_exported(
            [(r.item.invoice_id, r.item.line_no) for r in first.results], at=_later()
        )

        [reclaimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        store.record_result(_result(reclaimed, state=ItemState.DONE, source="tier3"))

        assert store.unexported(10, after=first.cursor).results == []
        assert [r.item.invoice_id for r in store.unexported(10).results] == ["INV-0"]

    def test_a_review_after_export_is_owed_once(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        ref = (item.invoice_id, item.line_no)
        store.mark_exported([ref], at=_later())
        store.record_review(
            *ref, category="bebidas", by="analyst@example.org", at=_much_later(), note=None
        )

        offered = store.unexported(10)
        assert [(r.item.invoice_id, r.item.line_no) for r in offered.results] == [ref]
        assert offered.cursor is None
        store.mark_exported([ref], at=_much_later() + timedelta(minutes=1))
        assert store.unexported(10).results == []
        assert store.has_unexported() is False

    def test_awaiting_tier3_with_a_finalized_at_is_not_owed(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3))
        assert store.get_result(item.invoice_id, item.line_no).finalized_at is not None
        assert store.unexported(10).results == []
        assert store.has_unexported() is False

    def test_a_review_owed_item_is_offered_before_never_exported_ones(self) -> None:
        store = self.make_store()
        store.insert_items(_items(3))
        claimed = {i.invoice_id: i for i in store.claim_pending(3)}
        store.record_result(_result(claimed["INV-0"], state=ItemState.LOW_CONFIDENCE))
        ref = ("INV-0", claimed["INV-0"].line_no)
        store.mark_exported([ref], at=_later())
        store.record_result(_result(claimed["INV-1"], state=ItemState.DONE))
        store.record_result(_result(claimed["INV-2"], state=ItemState.DONE))
        store.record_review(
            *ref, category="bebidas", by="analyst@example.org", at=_much_later(), note=None
        )

        batch = store.unexported(2)
        assert [r.item.invoice_id for r in batch.results] == ["INV-0", "INV-1"]
        assert batch.cursor is not None
        assert batch.cursor[0] == batch.results[1].finalized_at

    def test_corrections_are_offered_oldest_export_first(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        refs = {}
        for invoice_id, exported in (
            ("INV-0", _later() + timedelta(minutes=5)),
            ("INV-1", _later()),
        ):
            store.record_result(_result(claimed[invoice_id], state=ItemState.LOW_CONFIDENCE))
            refs[invoice_id] = (invoice_id, claimed[invoice_id].line_no)
            store.mark_exported([refs[invoice_id]], at=exported)
        store.record_review(
            *refs["INV-1"],
            category="bebidas",
            by="analyst@example.org",
            at=_much_later(),
            note=None,
        )
        store.record_review(
            *refs["INV-0"],
            category="bebidas",
            by="analyst@example.org",
            at=_much_later() - timedelta(minutes=1),
            note=None,
        )

        offered = store.unexported(10)
        assert [r.item.invoice_id for r in offered.results] == ["INV-1", "INV-0"]

    def test_a_cursor_does_not_hold_back_an_item_owed_through_a_review(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        store.record_result(_result(claimed["INV-0"], state=ItemState.LOW_CONFIDENCE))
        reviewed = ("INV-0", claimed["INV-0"].line_no)
        store.mark_exported([reviewed], at=_later())
        store.record_result(_result(claimed["INV-1"], state=ItemState.DONE))

        first = store.unexported(10)
        assert [r.item.invoice_id for r in first.results] == ["INV-1"]
        assert first.cursor is not None
        store.record_review(
            *reviewed, category="bebidas", by="analyst@example.org", at=_much_later(), note=None
        )

        offered = store.unexported(10, after=first.cursor)
        assert [(r.item.invoice_id, r.item.line_no) for r in offered.results] == [reviewed]
