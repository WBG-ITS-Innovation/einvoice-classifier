from __future__ import annotations

from datetime import timedelta

import pytest

from einvoice.conformance._fixtures import _item, _items, _policy, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import ItemState, Prediction


class ItemStoreTier3Contract(ItemStoreContractBase):
    def test_release_claims_returns_tier3_work_without_spending_a_retry(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))

        for _ in range(3):
            [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
            assert store.release_claims([claimed], to=ItemState.AWAITING_TIER3) == 1

        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        assert store.requeue(claimed, max_retries=1) is ItemState.PENDING, (
            "a release counted against the item's retries"
        )

    def test_a_released_item_keeps_its_attempt(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))
        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        store.release_claims([claimed], to=ItemState.AWAITING_TIER3)

        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        store.record_result(_result(claimed, source="tier3"))

        attempts = {p["attempt"] for p in store.predictions(item.invoice_id, item.line_no)}
        assert attempts == {1}
        assert set(store.get_result(item.invoice_id, item.line_no).tier_predictions) == {
            "tier1",
            "tier2",
            "tier3",
        }

    def test_release_claims_leaves_an_item_it_does_not_hold(self) -> None:
        store = self.make_store()
        waiting, finished, working = _items(3)
        store.insert_items([waiting, finished, working])
        for item in store.claim_pending(3):
            store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))
        [done] = [
            i
            for i in store.claim_pending(3, states=[ItemState.AWAITING_TIER3])
            if i.invoice_id == finished.invoice_id
        ]
        store.record_result(_result(done, source="tier3"))
        store.insert_items([_item(invoice_id="INV-fresh")])
        [fresh] = store.claim_pending(1)

        moved = store.release_claims(
            [waiting, finished, fresh, _item(invoice_id="INV-unknown")],
            to=ItemState.AWAITING_TIER3,
        )

        assert moved == 1
        assert store.get_result(finished.invoice_id, 1).state is ItemState.DONE
        assert [
            i.invoice_id
            for i in store.find_stuck(timedelta(seconds=-1), states=[ItemState.PROCESSING])
        ] == [fresh.invoice_id]
        assert {
            i.invoice_id
            for i in store.find_stuck(timedelta(seconds=-1), states=[ItemState.TIER3_PROCESSING])
        } == {working.invoice_id}

    def test_refresh_claims_restarts_the_stall_clock_of_a_claim_still_held(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))
        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        self.backdate_claim(store, claimed, timedelta(hours=2))
        stalled = timedelta(hours=1)
        assert [
            i.invoice_id for i in store.find_stuck(stalled, states=[ItemState.TIER3_PROCESSING])
        ] == [claimed.invoice_id]

        assert store.refresh_claims([claimed]) == 1

        assert store.find_stuck(stalled, states=[ItemState.TIER3_PROCESSING]) == []
        assert store.get_result(claimed.invoice_id, 1).state is ItemState.TIER3_PROCESSING

    def test_refresh_claims_leaves_an_item_it_does_not_hold(self) -> None:
        store = self.make_store()
        waiting, finished, working = _items(3)
        store.insert_items([waiting, finished, working])
        for item in store.claim_pending(3):
            store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))
        claimed = {
            i.invoice_id: i for i in store.claim_pending(3, states=[ItemState.AWAITING_TIER3])
        }
        store.record_result(_result(claimed[finished.invoice_id], source="tier3"))
        store.release_claims([claimed[waiting.invoice_id]], to=ItemState.AWAITING_TIER3)

        refreshed = store.refresh_claims(
            [waiting, finished, working, _item(invoice_id="INV-unknown")]
        )

        assert refreshed == 1
        assert store.get_result(waiting.invoice_id, 1).state is ItemState.AWAITING_TIER3
        assert store.get_result(finished.invoice_id, 1).state is ItemState.DONE
        assert store.refresh_claims([]) == 0

    @pytest.mark.parametrize("to", [ItemState.PENDING, ItemState.DONE, ItemState.TIER3_PROCESSING])
    def test_release_claims_refuses_any_target_but_awaiting_tier3(self, to: ItemState) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))
        [claimed] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])

        with pytest.raises(ValueError, match="to AWAITING_TIER3 only"):
            store.release_claims([claimed], to=to)
        assert [
            i.invoice_id
            for i in store.find_stuck(timedelta(seconds=-1), states=[ItemState.TIER3_PROCESSING])
        ] == [claimed.invoice_id], "a refused release touched the store"

    def test_a_tier3_pass_keeps_the_versions_of_the_tiers_before_it(self) -> None:
        from einvoice import jobs
        from einvoice.cache import InMemoryCache
        from einvoice.cascade import build_item_classifier
        from einvoice.classifiers import ScriptedClassifier
        from einvoice.tiers import TierSpec

        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            _result(item, state=ItemState.AWAITING_TIER3, category="alimentos", tier2="lacteos")
        )
        tier3 = ScriptedClassifier(
            "tier3", "tier3-v9", "v1", {"aceite": [Prediction("alimentos", 0.99)]}
        )
        cache = InMemoryCache()
        classifier = build_item_classifier(
            cache=cache,
            taxonomy_version="v1",
            policy=_policy(),
            tiers=(
                TierSpec(
                    name="tier3", classifier=tier3, threshold="tau3", receives_candidates=True
                ),
            ),
        )

        jobs.tier3_once(store, cache, classifier, limit=1)

        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.final_source == "tier3"
        assert stored.model_versions == {
            "tier1": "stub-1",
            "tier2": "stub-2",
            "tier3": "tier3-v9",
        }, f"the tier-3 pass recorded {stored.model_versions}"

    def test_has_awaiting_tier3_follows_the_tier3_queue(self) -> None:
        store = self.make_store()
        assert store.has_awaiting_tier3() is False
        store.insert_items(_items(1))
        [item] = store.claim_pending(1)
        store.record_result(
            _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None)
        )
        assert store.has_awaiting_tier3() is True
        store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
        assert store.has_awaiting_tier3() is False
