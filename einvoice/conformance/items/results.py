from __future__ import annotations

from einvoice.conformance._fixtures import _item, _items, _result
from einvoice.conformance.items._base import ItemStoreContractBase
from einvoice.types import ItemState, Prediction


class ItemStoreResultsContract(ItemStoreContractBase):
    def test_recording_a_result_persists_the_acceptance_context(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        store.record_result(_result(item))

        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.final_category == "alimentos"
        assert stored.thresholds.band_id == "standard"
        assert stored.thresholds.policy_version == "v1"

    def test_recording_the_same_result_twice_does_not_duplicate_predictions(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        store.record_result(_result(item))
        store.record_result(_result(item))

        assert len(store.predictions(item.invoice_id, item.line_no)) == 1

    def test_recording_a_result_for_an_item_never_inserted_persists_the_full_decision(self) -> None:
        store = self.make_store()
        result = _result(_item())

        store.record_result(result)

        stored = store.get_result(result.item.invoice_id, result.item.line_no)
        assert stored.final_category == "alimentos"
        assert stored.final_confidence == 0.9
        assert stored.final_source == "tier1"
        assert stored.taxonomy_version == "v1"
        assert stored.model_versions == {"tier1": "stub-1"}
        assert stored.thresholds is not None
        assert stored.thresholds.band_id == "standard"

    def test_predictions_are_append_only_across_tiers(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]

        store.append_predictions(item, "tier1", [Prediction("a", 0.1)])
        store.append_predictions(item, "tier2", [Prediction("b", 0.2)])

        tiers = {p["tier"] for p in store.predictions(item.invoice_id, item.line_no)}
        assert tiers == {"tier1", "tier2"}

    def test_reclassifying_after_a_requeue_appends_a_new_attempt(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))

        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        assert store.requeue(stalled, max_retries=3) is ItemState.PENDING

        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.DONE, category="bebidas"))

        by_attempt = {
            p["attempt"]: p["predictions"][0].category
            for p in store.predictions(item.invoice_id, item.line_no)
            if p["tier"] == "tier1"
        }
        assert by_attempt == {1: "alimentos", 2: "bebidas"}

        stored = store.get_result(item.invoice_id, item.line_no)
        assert stored.final_category == "bebidas"
        assert stored.tier_predictions["tier1"][0].category == "bebidas"

    def test_get_result_reflects_only_the_latest_attempts_tiers(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            _result(item, state=ItemState.AWAITING_TIER3, category="alimentos", tier2="lacteos")
        )

        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        assert store.requeue(stalled, max_retries=3) is ItemState.PENDING

        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.DONE, category="bebidas"))

        stored = store.get_result(item.invoice_id, item.line_no)
        assert set(stored.tier_predictions) == {"tier1"}
        assert stored.tier_predictions["tier1"][0].category == "bebidas"

        history = store.predictions(item.invoice_id, item.line_no)
        assert {p["attempt"] for p in history} == {1, 2}
        assert {p["tier"] for p in history if p["attempt"] == 1} == {"tier1", "tier2"}

    def test_tier_predictions_answers_each_item_its_stored_tiers(self) -> None:
        store = self.make_store()
        first, second, bare = _items(3)
        store.insert_items([first, second, bare])
        claimed = {i.invoice_id: i for i in store.claim_pending(3)}
        store.record_result(
            _result(
                claimed[first.invoice_id],
                state=ItemState.AWAITING_TIER3,
                category="alimentos",
                tier2="lacteos",
            )
        )
        store.record_result(
            _result(
                claimed[second.invoice_id],
                state=ItemState.AWAITING_TIER3,
                category="bebidas",
            )
        )

        answer = store.tier_predictions([first, second, bare, _item(invoice_id="INV-unknown")])

        assert answer == {
            (first.invoice_id, 1): {
                "tier1": [Prediction("alimentos", 0.9)],
                "tier2": [Prediction("lacteos", 0.8)],
            },
            (second.invoice_id, 1): {"tier1": [Prediction("bebidas", 0.9)]},
        }

    def test_tier_predictions_reads_only_the_latest_attempt(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(
            _result(item, state=ItemState.AWAITING_TIER3, category="alimentos", tier2="lacteos")
        )
        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        store.requeue(stalled, max_retries=3)
        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.AWAITING_TIER3, category="bebidas"))

        answer = store.tier_predictions([item])

        assert answer == {(item.invoice_id, 1): {"tier1": [Prediction("bebidas", 0.9)]}}

    def test_tier_predictions_of_no_items_is_empty(self) -> None:
        assert self.make_store().tier_predictions([]) == {}

    def test_tier_model_versions_reads_the_latest_attempts_versions(self) -> None:
        store = self.make_store()
        first, bare = _items(2)
        store.insert_items([first, bare])
        claimed = {i.invoice_id: i for i in store.claim_pending(2)}
        store.record_result(
            _result(
                claimed[first.invoice_id],
                state=ItemState.AWAITING_TIER3,
                category="alimentos",
                tier2="lacteos",
            )
        )
        stalled = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])[0]
        store.requeue(stalled, max_retries=3)
        reclaimed = store.claim_pending(1)[0]
        store.record_result(_result(reclaimed, state=ItemState.AWAITING_TIER3, category="bebidas"))

        answer = store.tier_model_versions([first, bare, _item(invoice_id="INV-unknown")])

        assert answer == {(first.invoice_id, 1): {"tier1": "stub-1"}}
        assert store.tier_model_versions([]) == {}

    def test_get_result_returns_a_decision_that_is_not_yet_terminal(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, state=ItemState.AWAITING_TIER3, category="alimentos"))

        stored = store.get_result(item.invoice_id, item.line_no)

        assert stored is not None, "a deferred item's recorded decision was hidden"
        assert stored.state is ItemState.AWAITING_TIER3
        assert stored.final_category == "alimentos"

    def test_get_result_keeps_a_source_no_tier_produced(self) -> None:
        store = self.make_store()
        store.insert_items([_item()])
        item = store.claim_pending(1)[0]
        store.record_result(_result(item, source="intake_rule", category="servicios"))

        stored = store.get_result(item.invoice_id, item.line_no)

        assert stored.state is ItemState.DONE
        assert stored.final_source == "intake_rule"
        assert stored.final_category == "servicios"
        assert stored.tier_predictions == {}
