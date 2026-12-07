from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum

from taxonomy.schema import ABSTAINED as ABSTAINED
from thresholds.schema import Thresholds


class ItemState(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    AWAITING_TIER3 = "AWAITING_TIER3"
    TIER3_PROCESSING = "TIER3_PROCESSING"
    DONE = "DONE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    UNCLASSIFIABLE_NUMERIC = "UNCLASSIFIABLE_NUMERIC"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    FAILED = "FAILED"
    REVIEWED = "REVIEWED"


TERMINAL_STATES = frozenset(
    {
        ItemState.DONE,
        ItemState.LOW_CONFIDENCE,
        ItemState.UNCLASSIFIABLE_NUMERIC,
        ItemState.OUT_OF_SCOPE,
        ItemState.FAILED,
        ItemState.REVIEWED,
    }
)

INTAKE_RULE_SOURCE = "intake_rule"

REVIEWABLE_STATES = frozenset({ItemState.LOW_CONFIDENCE, ItemState.OUT_OF_SCOPE})

RULABLE_OUT_OF_SCOPE_STATES = frozenset({ItemState.LOW_CONFIDENCE})

REVIEWER_OUT_OF_SCOPE = "not_goods_or_services"

REVIEWER_OUT_OF_SCOPE_REASONS = (REVIEWER_OUT_OF_SCOPE, "insufficient_information")


@dataclass(frozen=True)
class Item:
    invoice_id: str
    line_no: int
    description: str
    line_value: Decimal | None = None
    currency: str | None = None
    context: dict = field(default_factory=dict)
    arrived_at: datetime | None = None


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float


@dataclass(frozen=True)
class Review:
    category: str | None
    by: str
    at: datetime
    note: str | None = None
    out_of_scope_reason: str | None = None


@dataclass(frozen=True)
class WriteReceipt:
    written: int
    sink: str
    parts: tuple[WriteReceipt, ...] = ()


@dataclass(frozen=True)
class ClassificationResult:
    item: Item
    state: ItemState
    final_category: str | None
    final_confidence: float | None
    final_source: str | None
    tier_predictions: dict[str, list[Prediction]] = field(default_factory=dict)
    model_versions: dict[str, str] = field(default_factory=dict)
    taxonomy_version: str | None = None
    thresholds: Thresholds | None = None
    review: Review | None = None
    finalized_at: datetime | None = None
    error: str | None = None
    out_of_scope_reason: str | None = None
    intake_rule: str | None = None
    normalized: str | None = None
    cache_source_tier: str | None = None


def check_out_of_scope(result: ClassificationResult) -> None:
    if (result.state is ItemState.OUT_OF_SCOPE) != (result.out_of_scope_reason is not None):
        raise ValueError(
            f"{result.item.invoice_id}/{result.item.line_no}: an out-of-scope reason belongs "
            f"to an OUT_OF_SCOPE result and to no other; got state {result.state} "
            f"with reason {result.out_of_scope_reason!r}"
        )


ExportCursor = tuple[datetime, str]


@dataclass(frozen=True)
class UnexportedBatch:
    results: Sequence[ClassificationResult]
    cursor: ExportCursor | None = None


@dataclass(frozen=True)
class PurgeOutcome:
    deleted: int
    retained_unexported: int = 0


@dataclass(frozen=True)
class PurgeRecord:
    run_id: str
    target: str
    retention: timedelta
    cutoff: datetime
    deleted: int
    retained: int
    chunks: int


def check_one_decision(category: str | None, out_of_scope_reason: str | None) -> None:
    if (category is None) == (out_of_scope_reason is None):
        raise ValueError(
            "a review records exactly one of a category and an out-of-scope reason; "
            f"got category {category!r} with reason {out_of_scope_reason!r}"
        )


@dataclass(frozen=True)
class HeldItem:
    item: Item
    thresholds: Thresholds | None
    tier_predictions: dict[str, list[Prediction]] = field(default_factory=dict)
    model_versions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HeldBatch:
    items: Sequence[HeldItem]
    cursor: str | None = None


@dataclass(frozen=True)
class Resettlement:
    invoice_id: str
    line_no: int
    category: str
    confidence: float
    source: str
    thresholds: Thresholds
