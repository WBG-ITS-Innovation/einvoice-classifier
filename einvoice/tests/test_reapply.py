from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from einvoice.adapters.memory import InMemoryAuditLog, InMemoryItemStore
from einvoice.conformance.items.reapply import _hold
from einvoice.jobs import reapply_policy
from einvoice.jobs.reapply import NO_PREDICTIONS, STAYS, VERSION_MISMATCH, decide
from einvoice.types import ABSTAINED, HeldItem, Item, ItemState, Prediction, Resettlement
from thresholds.schema import (
    PLACEHOLDER_MARKER,
    Band,
    ThresholdPolicy,
    Thresholds,
    placeholder_refusal,
    validate_policy,
)

_POLICY = ThresholdPolicy(
    version="v9",
    currency="XTS",
    unknown_value_band="standard",
    bands=[
        Band("standard", Decimal("0"), Decimal("1000"), 0.80, 0.60, 0.50),
        Band("high", Decimal("1000"), None, 0.95, 0.90, 0.90),
    ],
)


def _item(invoice_id: str = "INV-1", value: str | None = "100", currency: str = "XTS") -> Item:
    return Item(
        invoice_id=invoice_id,
        line_no=1,
        description="aceite",
        line_value=None if value is None else Decimal(value),
        currency=currency,
    )


def _held(
    tier3: list[Prediction] | None = None,
    tier1: list[Prediction] | None = None,
    value: str | None = "100",
    versions: dict[str, str] | None = None,
    currency: str = "XTS",
) -> HeldItem:
    predictions: dict[str, list[Prediction]] = {}
    if tier1 is not None:
        predictions["tier1"] = tier1
    if tier3 is not None:
        predictions["tier3"] = tier3
    return HeldItem(
        item=_item(value=value, currency=currency),
        thresholds=Thresholds(0.8, 0.6, 1.0, "standard", "v4"),
        tier_predictions=predictions,
        model_versions=versions or {"tier1": "t1", "tier3": "t3"},
    )


class TestDecide:
    def test_a_tier3_answer_at_the_new_bar_is_accepted(self) -> None:
        decision = decide(_held(tier3=[Prediction("bebidas", 0.5)]), _POLICY)

        assert decision.outcome == "DONE via tier3"
        assert decision.change.category == "bebidas"
        assert decision.change.confidence == 0.5
        assert decision.change.source == "tier3"
        assert decision.change.thresholds == Thresholds(0.8, 0.6, 0.5, "standard", "v9")

    def test_a_tier3_answer_below_the_new_bar_stays(self) -> None:
        decision = decide(_held(tier3=[Prediction("bebidas", 0.49)]), _POLICY)

        assert decision.outcome == STAYS
        assert decision.change is None

    def test_the_bar_is_the_band_the_line_value_falls_in_under_the_new_policy(self) -> None:
        decision = decide(_held(tier3=[Prediction("bebidas", 0.6)], value="1000"), _POLICY)

        assert decision.outcome == STAYS
        assert decision.thresholds.band_id == "high"

    def test_an_unusable_value_takes_the_unknown_band_or_the_strictest_when_asked(self) -> None:
        held = _held(tier3=[Prediction("bebidas", 0.6)], value=None)

        assert decide(held, _POLICY).outcome == "DONE via tier3"
        strict = decide(held, _POLICY, strict_unknown_value=True)
        assert (strict.thresholds.band_id, strict.outcome) == ("high", STAYS)

    def test_a_foreign_currency_takes_the_unknown_band(self) -> None:
        decision = decide(
            _held(tier3=[Prediction("bebidas", 0.6)], value="5000", currency="EUR"), _POLICY
        )

        assert decision.thresholds.band_id == "standard"

    def test_an_abstention_is_never_accepted_however_confident(self) -> None:
        decision = decide(_held(tier3=[Prediction(ABSTAINED, 0.99)]), _POLICY)

        assert decision.outcome == STAYS

    def test_tiers_are_replayed_in_cascade_order(self) -> None:
        held = _held(tier1=[Prediction("alimentos", 0.85)], tier3=[Prediction("bebidas", 0.99)])

        decision = decide(held, _POLICY)

        assert decision.change.source == "tier1"
        assert decision.change.category == "alimentos"

    def test_a_tier_below_its_own_bar_falls_through_to_the_next(self) -> None:
        held = _held(tier1=[Prediction("alimentos", 0.79)], tier3=[Prediction("bebidas", 0.5)])

        decision = decide(held, _POLICY)

        assert decision.change.source == "tier3"

    def test_a_confidence_is_never_compared_against_another_tier_s_bar(self) -> None:
        held = _held(tier1=[Prediction("alimentos", 0.55)])

        assert decide(held, _POLICY).outcome == STAYS

    def test_an_answer_from_another_model_version_is_not_accepted(self) -> None:
        held = _held(tier3=[Prediction("bebidas", 0.9)], versions={"tier3": "old"})

        decision = decide(held, _POLICY, model_versions={"tier3": "new"})

        assert decision.outcome == VERSION_MISMATCH
        assert decision.change is None
        assert decide(held, _POLICY, model_versions={"tier3": "old"}).change is not None

    def test_an_item_with_no_predictions_is_counted_apart(self) -> None:
        assert decide(_held(), _POLICY).outcome == NO_PREDICTIONS


def _store_holding(*answers: float) -> tuple[InMemoryItemStore, list[Item]]:
    store = InMemoryItemStore()
    items: list[Item] = []
    for n, confidence in enumerate(answers):
        item = _item(invoice_id=f"INV-{n}")
        _hold(store, item, [Prediction("bebidas", confidence)])
        items.append(item)
    return store, items


class TestReapplyPolicy:
    def test_a_dry_run_counts_and_writes_nothing(self) -> None:
        store, items = _store_holding(0.6, 0.4, 0.7)
        audit = InMemoryAuditLog()

        report = reapply_policy(store, _POLICY, apply=False, batch_size=2, audit=audit)

        assert (report.scanned, report.qualified, report.moved) == (3, 2, 0)
        assert report.by_band == {("standard", "DONE via tier3"): 2, ("standard", STAYS): 1}
        assert report.from_policy == {"v1": 3}
        assert report.batches == 2
        assert all(
            store.get_result(i.invoice_id, 1).state is ItemState.LOW_CONFIDENCE for i in items
        )
        assert list(audit.entries()) == []

    def test_apply_moves_what_qualifies_and_audits_each_batch_and_the_run(self) -> None:
        store, items = _store_holding(0.6, 0.4, 0.7)
        audit = InMemoryAuditLog()

        report = reapply_policy(store, _POLICY, apply=True, batch_size=2, audit=audit)

        assert (report.qualified, report.moved, report.raced) == (2, 2, 0)
        states = {i.invoice_id: store.get_result(i.invoice_id, 1).state for i in items}
        assert states == {
            "INV-0": ItemState.DONE,
            "INV-1": ItemState.LOW_CONFIDENCE,
            "INV-2": ItemState.DONE,
        }
        batches = list(audit.entries("threshold_reapply"))
        assert sum(entry["moved"] for entry in batches) == 2
        assert sorted(row[0] for entry in batches for row in entry["items"]) == ["INV-0", "INV-2"]
        [run] = audit.entries("threshold_reapply_run")
        assert run["policy_version"] == "v9"
        assert run["moved"] == 2

    def test_a_second_run_finds_nothing_left_to_move(self) -> None:
        store, _ = _store_holding(0.6, 0.4)
        reapply_policy(store, _POLICY, apply=True)

        again = reapply_policy(store, _POLICY, apply=True)

        assert (again.scanned, again.qualified, again.moved) == (1, 0, 0)

    def test_a_limited_run_resumes_from_its_cursor(self) -> None:
        store, _ = _store_holding(0.6, 0.6, 0.6, 0.6, 0.6)

        first = reapply_policy(store, _POLICY, apply=False, batch_size=2, limit=3)
        rest = reapply_policy(store, _POLICY, apply=False, batch_size=2, after=first.cursor)

        assert (first.scanned, first.exit_reason) == (3, "limit")
        assert (rest.scanned, rest.exit_reason) == (2, "drained")

    def test_an_item_reviewed_between_the_read_and_the_write_is_counted_as_raced(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, items = _store_holding(0.6, 0.6)
        real = store.resettle

        def review_first(changes: Sequence[Resettlement]) -> list[tuple[str, int]]:
            store.record_review(
                items[0].invoice_id,
                1,
                category="alimentos",
                by="a@example.org",
                at=datetime.now(UTC),
            )
            return real(changes)

        monkeypatch.setattr(store, "resettle", review_first)

        report = reapply_policy(store, _POLICY, apply=True)

        assert (report.qualified, report.moved, report.raced) == (2, 1, 1)
        assert store.get_result(items[0].invoice_id, 1).state is ItemState.REVIEWED

    def test_a_non_positive_batch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="batch_size must be positive"):
            reapply_policy(InMemoryItemStore(), _POLICY, apply=False, batch_size=0)


class TestPlaceholder:
    def test_a_policy_carrying_the_marker_is_refused(self) -> None:
        policy = replace(_POLICY, description=f"{PLACEHOLDER_MARKER} - fill from the runbook")

        assert "is a placeholder (description carries" in str(placeholder_refusal(policy))

    def test_a_marker_in_a_band_note_is_refused(self) -> None:
        bands = [replace(_POLICY.bands[0], notes=PLACEHOLDER_MARKER), _POLICY.bands[1]]

        assert "band 'standard' notes" in str(placeholder_refusal(replace(_POLICY, bands=bands)))

    def test_a_policy_without_it_passes(self) -> None:
        assert placeholder_refusal(_POLICY) is None

    def test_validation_refuses_a_placeholder_so_no_command_can_run_one(self) -> None:
        policy = replace(_POLICY, description=f"{PLACEHOLDER_MARKER} - fill from the runbook")

        assert validate_policy(policy) == [placeholder_refusal(policy)]
