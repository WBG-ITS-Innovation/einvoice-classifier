from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from einvoice.types import (
    REVIEWABLE_STATES,
    TERMINAL_STATES,
    ClassificationResult,
    Item,
    ItemState,
    Prediction,
    WriteReceipt,
)
from thresholds.schema import Thresholds


def _item(**overrides):
    defaults = {
        "invoice_id": "INV-1",
        "line_no": 1,
        "description": "ACEITE DE OLIVA 1L",
        "line_value": Decimal("450.00"),
        "currency": "XTS",
        "context": {},
        "arrived_at": datetime(2026, 8, 12, tzinfo=UTC),
    }
    return Item(**{**defaults, **overrides})


def test_item_carries_typed_value_and_currency():
    item = _item()

    assert item.line_value == Decimal("450.00")
    assert item.currency == "XTS"


def test_item_value_and_currency_are_optional():
    item = _item(line_value=None, currency=None)

    assert item.line_value is None
    assert item.currency is None


def test_item_context_holds_classifier_only_signals():
    item = _item(
        context={
            "seller_activity_code": "4711",
            "seller_activity_description": "Venta al por menor de alimentos",
        }
    )

    assert item.context["seller_activity_code"] == "4711"


def test_item_is_frozen():
    item = _item()

    with pytest.raises(FrozenInstanceError):
        item.description = "changed"


def test_item_states_cover_the_hld_lifecycle():
    assert {s.value for s in ItemState} == {
        "PENDING",
        "PROCESSING",
        "AWAITING_TIER3",
        "TIER3_PROCESSING",
        "DONE",
        "LOW_CONFIDENCE",
        "UNCLASSIFIABLE_NUMERIC",
        "OUT_OF_SCOPE",
        "FAILED",
        "REVIEWED",
    }


def test_an_item_awaiting_review_has_finished_and_been_answered_by_no_category():
    assert {ItemState.LOW_CONFIDENCE, ItemState.OUT_OF_SCOPE} == REVIEWABLE_STATES
    assert REVIEWABLE_STATES <= TERMINAL_STATES


def test_item_state_is_a_string_enum():
    assert ItemState.DONE == "DONE"
    assert f"{ItemState.DONE}" == "DONE"


def test_prediction_pairs_category_with_confidence():
    prediction = Prediction(category="alimentos", confidence=0.91)

    assert prediction.category == "alimentos"
    assert prediction.confidence == 0.91


def test_classification_result_carries_threshold_audit_identifiers():
    thresholds = Thresholds(
        tau1=0.70, tau2=0.60, tau3=0.50, band_id="standard", policy_version="v1"
    )
    result = ClassificationResult(
        item=_item(),
        state=ItemState.DONE,
        final_category="alimentos",
        final_confidence=0.91,
        final_source="tier1",
        tier_predictions={"tier1": [Prediction("alimentos", 0.91)]},
        model_versions={"tier1": "stub-1"},
        taxonomy_version="v1",
        thresholds=thresholds,
    )

    assert result.thresholds.band_id == "standard"
    assert result.thresholds.policy_version == "v1"
    assert result.error is None


def test_classification_result_can_represent_a_failure():
    result = ClassificationResult(
        item=_item(),
        state=ItemState.FAILED,
        final_category=None,
        final_confidence=None,
        final_source=None,
        tier_predictions={},
        model_versions={},
        taxonomy_version="v1",
        thresholds=None,
        error="boom",
    )

    assert result.state is ItemState.FAILED
    assert result.final_category is None
    assert result.error == "boom"


def test_a_receipt_from_a_leaf_sink_has_no_parts():
    receipt = WriteReceipt(written=3, sink="file:/tmp/out.csv")
    assert receipt.written == 3
    assert receipt.parts == ()


def test_a_fan_out_receipt_carries_each_child():
    child_a = WriteReceipt(written=3, sink="postgres")
    child_b = WriteReceipt(written=3, sink="file:/tmp/out.csv")
    receipt = WriteReceipt(written=3, sink="multi", parts=(child_a, child_b))
    assert [part.sink for part in receipt.parts] == ["postgres", "file:/tmp/out.csv"]
    assert {part.written for part in receipt.parts} == {3}


def test_a_result_carries_no_review_or_finalization_until_a_store_adds_them():
    result = ClassificationResult(
        item=Item(invoice_id="INV-1", line_no=1, description="cafe"),
        state=ItemState.DONE,
        final_category="alimentos",
        final_confidence=0.9,
        final_source="tier1",
    )
    assert result.review is None
    assert result.finalized_at is None
