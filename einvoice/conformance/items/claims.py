from __future__ import annotations

import threading
from datetime import timedelta

import pytest

from einvoice.conformance._fixtures import _item, _items, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import Item, ItemState


class ItemStoreClaimsContract(ItemStoreContractBase):
    def test_inserts_items_as_pending(self) -> None:
        store = self.make_store()

        assert store.insert_items(_items(3)) == 3
        assert len(store.claim_pending(10)) == 3

    def test_reinserting_the_same_natural_key_is_a_no_op(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])

        assert store.insert_items([_item()]) == 0
        assert len(store.claim_pending(10)) == 1

    def test_a_natural_key_repeated_within_one_batch_is_inserted_once_first_wins(self) -> None:
        store = self.make_store()

        inserted = store.insert_items(
            [_item(description="aceite"), _item(invoice_id="INV-2"), _item(description="arroz")]
        )

        assert inserted == 2
        claimed = {item.invoice_id: item.description for item in store.claim_pending(10)}
        assert claimed == {"INV-1": "aceite", "INV-2": "aceite"}

    def test_the_natural_key_is_invoice_id_plus_line_no(self) -> None:
        store = self.make_store()

        inserted = store.insert_items(
            [_item(invoice_id="INV-1", line_no=1), _item(invoice_id="INV-1", line_no=2)]
        )

        assert inserted == 2

    def test_claim_respects_the_limit(self) -> None:
        store = self.make_store()
        store.insert_items(_items(5))

        assert len(store.claim_pending(2)) == 2

    def test_a_claimed_item_is_not_claimed_again(self) -> None:
        store = self.make_store()
        store.insert_items(_items(3))

        first = store.claim_pending(3)
        second = store.claim_pending(3)

        assert len(first) == 3
        assert second == []

    def test_concurrent_claimers_never_receive_the_same_item(self) -> None:
        store = self.make_store()
        store.insert_items(_items(200))

        claimed: list[Item] = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            mine = []
            for _ in range(100):
                batch = store.claim_pending(5)
                if not batch:
                    break
                mine.extend(batch)
            with lock:
                claimed.extend(mine)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        keys = [(i.invoice_id, i.line_no) for i in claimed]
        assert len(keys) == 200, f"expected every item claimed once, got {len(keys)}"
        assert len(set(keys)) == 200, "an item was claimed by more than one worker"

    def test_ordered_claim_returns_highest_value_first_when_declared(self) -> None:
        store = self.make_store()
        if not store.capabilities.ordered_claim:
            pytest.skip("adapter does not declare ordered_claim")
        store.insert_items(
            [
                _item(invoice_id="cheap", value="10"),
                _item(invoice_id="dear", value="900000"),
                _item(invoice_id="mid", value="5000"),
            ]
        )

        claimed = store.claim_pending(3, order_by="line_value DESC")

        assert [i.invoice_id for i in claimed] == ["dear", "mid", "cheap"]

    def test_ordered_claim_puts_unknown_value_first_when_declared(self) -> None:
        store = self.make_store()
        if not store.capabilities.ordered_claim:
            pytest.skip("adapter does not declare ordered_claim")
        store.insert_items(
            [_item(invoice_id="known", value="100"), _item(invoice_id="unknown", value=None)]
        )

        claimed = store.claim_pending(2, order_by="line_value DESC")

        assert claimed[0].invoice_id == "unknown"

    def test_an_unsupported_order_by_is_refused(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])

        with pytest.raises(ValueError):
            store.claim_pending(1, order_by="arrived_at DESC")

    def test_claiming_pending_work_marks_it_processing(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])

        item = store.claim_pending(1)[0]

        assert store.transition(item, to=ItemState.DONE, expected=ItemState.PROCESSING)

    def test_claiming_tier3_work_marks_it_tier3_processing(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.transition(item, to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)

        claimed = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]

        assert store.transition(claimed, to=ItemState.DONE, expected=ItemState.TIER3_PROCESSING), (
            "a tier-3 claim must be marked TIER3_PROCESSING, not PROCESSING"
        )

    def test_claiming_an_unclaimable_state_is_refused(self) -> None:
        store = self.make_store()

        with pytest.raises(ValueError):
            store.claim_pending(1, states=[ItemState.DONE])

    def test_transition_from_the_expected_state_succeeds(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        assert store.transition(item, to=ItemState.DONE, expected=ItemState.PROCESSING)

    def test_transition_from_an_unexpected_state_is_refused_and_changes_nothing(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.transition(item, to=ItemState.DONE, expected=ItemState.PROCESSING)

        assert not store.transition(item, to=ItemState.PENDING, expected=ItemState.PROCESSING)
        assert store.claim_pending(10) == [], "a finished item became claimable again"

    def test_find_stuck_returns_only_items_older_than_the_threshold(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        store.claim_pending(2)

        assert store.find_stuck(timedelta(hours=1)) == []
        assert len(store.find_stuck(timedelta(seconds=-1))) == 2

    def test_find_stuck_never_returns_a_finished_item(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item))

        assert store.find_stuck(timedelta(seconds=-1)) == []

    def test_find_stuck_can_be_scoped_to_states(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        first, second = store.claim_pending(2)
        store.transition(second, to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)
        store.claim_pending(1, states=[ItemState.AWAITING_TIER3])

        tier12 = store.find_stuck(timedelta(seconds=-1), states=[ItemState.PROCESSING])
        tier3 = store.find_stuck(timedelta(seconds=-1), states=[ItemState.TIER3_PROCESSING])

        assert [i.invoice_id for i in tier12] == [first.invoice_id]
        assert [i.invoice_id for i in tier3] == [second.invoice_id]

    def test_find_stuck_unscoped_returns_every_claimed_state(self) -> None:
        store = self.make_store()
        store.insert_items(_items(2))
        items = store.claim_pending(2)
        store.transition(items[1], to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)
        store.claim_pending(1, states=[ItemState.AWAITING_TIER3])

        assert len(store.find_stuck(timedelta(seconds=-1))) == 2

    def test_find_stuck_excludes_a_terminal_state_reached_by_transition_alone(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.transition(item, to=ItemState.DONE, expected=ItemState.PROCESSING)

        assert store.find_stuck(timedelta(seconds=-1), states=[ItemState.DONE]) == []

    def test_requeue_returns_a_stuck_item_to_pending(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        assert store.requeue(item, max_retries=3) is ItemState.PENDING
        assert [i.invoice_id for i in store.claim_pending(1)] == [item.invoice_id]

    def test_requeue_fails_an_item_once_its_retries_are_spent(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])

        states = []
        for _ in range(3):
            item = store.claim_pending(1)[0]
            states.append(store.requeue(item, max_retries=2))

        assert states == [ItemState.PENDING, ItemState.PENDING, ItemState.FAILED]
        assert store.claim_pending(1) == [], "a failed item must not be claimable"

    def test_requeue_ignores_an_item_that_is_not_claimed(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.requeue(item, max_retries=2)

        assert store.requeue(item, max_retries=2) is ItemState.PENDING

        item = store.claim_pending(1)[0]
        assert store.requeue(item, max_retries=2) is ItemState.PENDING
        item = store.claim_pending(1)[0]
        assert store.requeue(item, max_retries=2) is ItemState.FAILED

    def test_requeue_never_resurrects_a_finished_item(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item))

        assert store.requeue(item, max_retries=3) is ItemState.DONE
        assert store.claim_pending(1) == []

    def test_requeue_fails_an_item_that_was_never_inserted(self) -> None:
        store = self.make_store()

        assert store.requeue(_item(), max_retries=3) is ItemState.FAILED

    def test_declared_capabilities_match_observed_behaviour(self) -> None:
        store = self.make_store()
        caps = store.capabilities

        if caps.ordered_claim:
            store.insert_items(
                [_item(invoice_id="a", value="1"), _item(invoice_id="b", value="99999")]
            )
            claimed = store.claim_pending(2, order_by="line_value DESC")
            assert claimed[0].invoice_id == "b", "ordered_claim declared but not honoured"

    def test_without_atomic_multi_entity_write_idempotency_still_holds(self) -> None:
        store = self.make_store()
        if store.capabilities.atomic_multi_entity_write:
            pytest.skip("adapter declares atomic_multi_entity_write")

        store.insert_items([_item()])
        assert store.insert_items([_item()]) == 0

    def test_has_pending_follows_the_pending_queue(self) -> None:
        store = self.make_store()
        assert store.has_pending() is False
        store.insert_items(_items(1))
        assert store.has_pending() is True
        store.claim_pending(1)
        assert store.has_pending() is False
