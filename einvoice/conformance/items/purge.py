from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice.conformance._fixtures import _item, _items, _later, _much_later, _now, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import ItemState


class ItemStorePurgeContract(ItemStoreContractBase):
    def test_purge_removes_finished_items_and_their_predictions(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item))
        store.mark_exported([(item.invoice_id, item.line_no)], at=_later())

        outcome = store.purge(datetime.now(UTC) + timedelta(days=1))

        assert outcome.deleted == 1
        assert store.predictions(item.invoice_id, item.line_no) == []

    def test_purge_never_removes_unfinished_work_however_old(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        store.claim_pending(1)

        assert store.purge(datetime.now(UTC) + timedelta(days=365)).deleted == 0

    def test_purge_leaves_a_recently_finished_item_before_its_cutoff(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item))
        store.mark_exported([(item.invoice_id, item.line_no)], at=_later())

        outcome = store.purge(datetime.now(UTC) - timedelta(days=1))

        assert outcome.deleted == 0
        assert store.get_result(item.invoice_id, item.line_no) is not None

    def test_purge_leaves_an_item_that_still_owes_a_sink_an_answer(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0]))

        outcome = store.purge(_now() + timedelta(days=1))

        assert outcome.deleted == 0
        assert outcome.retained_unexported == 1
        assert store.get_result(claimed[0].invoice_id, claimed[0].line_no) is not None

    def test_purge_removes_an_item_once_a_sink_has_taken_it(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0]))
        ref = (claimed[0].invoice_id, claimed[0].line_no)
        store.mark_exported([ref], at=_later())

        outcome = store.purge(_now() + timedelta(days=1))

        assert outcome.deleted == 1

    def test_purge_leaves_an_item_reviewed_after_its_export(self) -> None:
        store = self.make_store()
        store.insert_items(_items(1))
        claimed = store.claim_pending(1)
        store.record_result(_result(claimed[0], state=ItemState.LOW_CONFIDENCE))
        ref = (claimed[0].invoice_id, claimed[0].line_no)
        store.mark_exported([ref], at=_later())
        store.record_review(
            *ref, category="bebidas", by="analyst@example.org", at=_much_later(), note=None
        )

        outcome = store.purge(_now() + timedelta(days=1))

        assert outcome.deleted == 0
        assert outcome.retained_unexported == 1

    def test_purge_removes_an_item_that_never_recorded_a_decision(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        assert store.requeue(item, max_retries=0) is ItemState.FAILED
        assert store.get_result(item.invoice_id, item.line_no) is None, (
            "no decision was ever recorded for this item"
        )

        outcome = store.purge(_now() + timedelta(days=1))

        assert outcome.deleted == 1

    def test_purge_deletes_at_most_its_limit_oldest_first(self) -> None:
        store = self.make_store()
        store.insert_items(_items(3))
        claimed = {i.invoice_id: i for i in store.claim_pending(3)}
        for invoice_id in ("INV-0", "INV-1", "INV-2"):
            store.record_result(_result(claimed[invoice_id]))
            store.mark_exported([(invoice_id, 1)], at=_later())

        outcome = store.purge(_now() + timedelta(days=1), limit=2)

        assert outcome.deleted == 2
        assert store.get_result("INV-0", 1) is None
        assert store.get_result("INV-1", 1) is None
        assert store.get_result("INV-2", 1) is not None

    def test_purge_refuses_a_non_positive_limit(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item))

        with pytest.raises(ValueError):
            store.purge(_now() + timedelta(days=1), limit=0)

        assert store.get_result(item.invoice_id, item.line_no) is not None

    def test_a_dry_run_reports_what_a_real_purge_would_delete_and_removes_nothing(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        store.record_result(_result(claimed["INV-0"]))
        store.mark_exported([("INV-0", 1)], at=_later())
        store.record_result(_result(claimed["INV-1"]))

        cutoff = _now() + timedelta(days=1)
        dry = store.purge(cutoff, dry_run=True)

        assert dry.deleted == 1
        assert dry.retained_unexported == 1
        assert store.get_result("INV-0", 1) is not None
        assert store.get_result("INV-1", 1) is not None

        real = store.purge(cutoff)

        assert real == dry
        assert store.get_result("INV-0", 1) is None
        assert store.get_result("INV-1", 1) is not None
