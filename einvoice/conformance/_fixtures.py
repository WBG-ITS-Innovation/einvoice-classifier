from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from einvoice.types import ClassificationResult, Item, ItemState, Prediction
from thresholds.schema import Band, ThresholdPolicy, Thresholds


def _item(
    invoice_id: str = "INV-1",
    line_no: int = 1,
    value: str | None = "100",
    description: str = "aceite",
    arrived_at: datetime | None = None,
) -> Item:
    return Item(
        invoice_id=invoice_id,
        line_no=line_no,
        description=description,
        line_value=None if value is None else Decimal(value),
        currency="XTS",
        arrived_at=arrived_at,
    )


def _items(n: int, value: str | None = None) -> list[Item]:
    return [
        _item(invoice_id=f"INV-{i}", line_no=1, value=value or str((i + 1) * 100)) for i in range(n)
    ]


def _now() -> datetime:
    return datetime.now(UTC)


def _later() -> datetime:
    return _now() + timedelta(hours=1)


def _much_later() -> datetime:
    return _now() + timedelta(hours=2)


_STUB_MODEL_VERSIONS = {"tier1": "stub-1", "tier2": "stub-2", "tier3": "stub-3"}


def _result(
    item: Item,
    state: ItemState = ItemState.DONE,
    category: str | None = "alimentos",
    *,
    tier2: str | None = None,
    source: str | None = "tier1",
    band: str = "standard",
    tier1_declined: bool = False,
) -> ClassificationResult:
    tier_predictions: dict[str, list[Prediction]] = {}
    if tier1_declined or source is None:
        tier_predictions["tier1"] = []
    elif source in ("tier1", "tier2", "tier3"):
        tier_predictions["tier1"] = [Prediction(category or "alimentos", 0.9)]
    if tier2 is not None:
        tier_predictions["tier2"] = [Prediction(tier2, 0.8)]
    if source in ("tier2", "tier3"):
        tier_predictions.setdefault("tier2", [Prediction(category or "alimentos", 0.8)])
    if source == "tier3":
        tier_predictions["tier3"] = [Prediction(category or "alimentos", 0.7)]

    return ClassificationResult(
        item=item,
        state=state,
        final_category=category,
        final_confidence=0.9 if category else None,
        final_source=source,
        tier_predictions=tier_predictions,
        model_versions={t: _STUB_MODEL_VERSIONS[t] for t in tier_predictions},
        taxonomy_version="v1",
        thresholds=Thresholds(0.7, 0.6, 0.5, band, "v1"),
        finalized_at=_now(),
    )


def _policy(version: str = "v1", valid: bool = True) -> ThresholdPolicy:
    bands = (
        [
            Band("low", Decimal("0"), Decimal("5000"), 0.55, 0.45, 0.40),
            Band("high", Decimal("5000"), None, 0.90, 0.85, 0.80),
        ]
        if valid
        else [
            Band("low", Decimal("0"), Decimal("5000"), 0.55, 0.45, 0.40),
            Band("high", Decimal("6000"), None, 0.90, 0.85, 0.80),
        ]
    )
    return ThresholdPolicy(
        version=version,
        currency="XTS",
        unknown_value_band="high",
        bands=bands,
    )


class _Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at

    def advance(self, by: timedelta) -> None:
        self.at = self.at + by


_PERIOD = "2026-11"
_STALE = timedelta(minutes=30)
