from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.adapters.memory.reapply import _ReapplyMixin
from einvoice.normalize import DEFAULT_NORMALIZATION, NormalizationConfig, normalize
from einvoice.ports import CLAIMED_STATE, ORDER_BY_KEYS, StoreCapabilities, check_release_target
from einvoice.types import (
    REVIEWABLE_STATES,
    RULABLE_OUT_OF_SCOPE_STATES,
    TERMINAL_STATES,
    ClassificationResult,
    ExportCursor,
    Item,
    ItemState,
    Prediction,
    PurgeOutcome,
    Review,
    UnexportedBatch,
    check_one_decision,
    check_out_of_scope,
)


def _key(invoice_id: str, line_no: int) -> tuple[str, int]:
    return (invoice_id, line_no)


class _Record:
    __slots__ = (
        "arrived_at",
        "claimed_at",
        "exported_at",
        "finalized_at",
        "id",
        "item",
        "normalized_description",
        "prediction_versions",
        "predictions",
        "result",
        "retry_count",
        "review",
        "state",
    )

    def __init__(self, item: Item):
        self.id = str(uuid.uuid4())
        self.item = item
        self.state = ItemState.PENDING
        self.claimed_at: datetime | None = None
        self.result: ClassificationResult | None = None
        self.predictions: list[dict[str, Any]] = []
        self.prediction_versions: dict[tuple[str, int], str] = {}
        self.retry_count = 0
        self.arrived_at: datetime | None = None
        self.normalized_description: str | None = None
        self.finalized_at: datetime | None = None
        self.exported_at: datetime | None = None
        self.review: Review | None = None


def _current_result(record: _Record) -> ClassificationResult:
    return replace(  # type: ignore[return-value, type-var]
        record.result,
        state=record.state,
        review=record.review,
        finalized_at=record.finalized_at,
    )


class InMemoryItemStore(_ReapplyMixin):
    def __init__(
        self,
        now: Callable[[], datetime] | None = None,
        normalization: NormalizationConfig = DEFAULT_NORMALIZATION,
    ):
        self._records: dict[tuple[str, int], _Record] = {}
        self._examples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))
        self._normalization = normalization

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def insert_items(self, items: Sequence[Item]) -> int:
        inserted = 0
        with self._lock:
            for item in items:
                key = _key(item.invoice_id, item.line_no)
                if key in self._records:
                    continue
                self._records[key] = self._new_record(item)
                inserted += 1
        return inserted

    def _new_record(self, item: Item) -> _Record:
        record = _Record(item)
        record.arrived_at = item.arrived_at or self._now()
        record.normalized_description = normalize(item.description, self._normalization)
        return record

    def claim_pending(
        self,
        limit: int,
        *,
        states: Sequence[ItemState] = (),
        order_by: str | None = None,
    ) -> list[Item]:
        wanted = set(states) if states else {ItemState.PENDING}
        unclaimable = wanted - set(CLAIMED_STATE)
        if unclaimable:
            raise ValueError(f"states are not claimable: {sorted(unclaimable)}")
        if order_by is not None and order_by not in ORDER_BY_KEYS:
            raise ValueError(f"unsupported order_by {order_by!r}; expected one of {ORDER_BY_KEYS}")
        with self._lock:
            candidates = [r for r in self._records.values() if r.state in wanted]
            if order_by:
                candidates = self._ordered(candidates, order_by)

            claimed = candidates[:limit]
            for record in claimed:
                record.state = CLAIMED_STATE[record.state]
                record.claimed_at = self._now()
            return [r.item for r in claimed]

    @staticmethod
    def _ordered(records: list[_Record], order_by: str) -> list[_Record]:
        descending = order_by.strip().lower().endswith("desc")

        def sort_key(record: _Record) -> tuple[int, Decimal]:
            value = record.item.line_value
            if value is None:
                return (1, Decimal(0))
            return (0, value)

        return sorted(records, key=sort_key, reverse=descending)

    def transition(self, item: Item, *, to: ItemState, expected: ItemState) -> bool:
        with self._lock:
            record = self._records.get(_key(item.invoice_id, item.line_no))
            if record is None or record.state is not expected:
                return False
            record.state = to
            return True

    def record_result(self, result: ClassificationResult) -> None:
        self.record_results([result])

    def record_results(self, results: Sequence[ClassificationResult]) -> None:
        for result in results:
            check_out_of_scope(result)
        with self._lock:
            for result in results:
                self._record(result)

    def _record(self, result: ClassificationResult) -> None:
        item = result.item
        record = self._records.get(_key(item.invoice_id, item.line_no))
        if record is None:
            record = self._new_record(item)
            self._records[_key(item.invoice_id, item.line_no)] = record

        record.result = result
        record.state = result.state
        record.claimed_at = None
        if record.finalized_at is None:
            record.finalized_at = self._now()

        attempt = record.retry_count + 1
        already_at_attempt = {(p["tier"], p["attempt"]) for p in record.predictions}
        for tier, predictions in result.tier_predictions.items():
            if (tier, attempt) in already_at_attempt:
                continue
            version = result.model_versions.get(tier)
            if version is not None:
                record.prediction_versions[(tier, attempt)] = version
            record.predictions.append(
                {
                    "tier": tier,
                    "attempt": attempt,
                    "predictions": list(predictions),
                    "recorded_at": self._now(),
                    "escalated": result.final_source != tier,
                }
            )

    def append_predictions(
        self,
        item: Item,
        tier: str,
        predictions: Sequence[Prediction],
        *,
        attempt: int = 1,
    ) -> None:
        with self._lock:
            record = self._records.get(_key(item.invoice_id, item.line_no))
            if record is None:
                return
            final_source = record.result.final_source if record.result is not None else None
            record.predictions.append(
                {
                    "tier": tier,
                    "attempt": attempt,
                    "predictions": list(predictions),
                    "recorded_at": self._now(),
                    "escalated": final_source != tier,
                }
            )

    def get_result(self, invoice_id: str, line_no: int) -> ClassificationResult | None:
        with self._lock:
            record = self._records.get(_key(invoice_id, line_no))
            if record is None or record.result is None:
                return None
            return _current_result(record)

    def predictions(self, invoice_id: str, line_no: int) -> list[Mapping[str, Any]]:
        with self._lock:
            record = self._records.get(_key(invoice_id, line_no))
            return list(record.predictions) if record else []

    def tier_predictions(
        self, items: Sequence[Item]
    ) -> dict[tuple[str, int], dict[str, list[Prediction]]]:
        answer: dict[tuple[str, int], dict[str, list[Prediction]]] = {}
        with self._lock:
            for item in items:
                key = _key(item.invoice_id, item.line_no)
                record = self._records.get(key)
                if record is None or not record.predictions:
                    continue
                latest = max(p["attempt"] for p in record.predictions)
                answer[key] = {
                    p["tier"]: list(p["predictions"])
                    for p in record.predictions
                    if p["attempt"] == latest
                }
        return answer

    def tier_model_versions(self, items: Sequence[Item]) -> dict[tuple[str, int], dict[str, str]]:
        answer: dict[tuple[str, int], dict[str, str]] = {}
        with self._lock:
            for item in items:
                key = _key(item.invoice_id, item.line_no)
                record = self._records.get(key)
                if record is None or not record.predictions:
                    continue
                latest = max(p["attempt"] for p in record.predictions)
                versions = {
                    tier: version
                    for (tier, attempt), version in record.prediction_versions.items()
                    if attempt == latest
                }
                if versions:
                    answer[key] = versions
        return answer

    def release_claims(self, items: Sequence[Item], *, to: ItemState) -> int:
        check_release_target(to)
        moved = 0
        with self._lock:
            for item in items:
                record = self._records.get(_key(item.invoice_id, item.line_no))
                if record is None or record.state is not ItemState.TIER3_PROCESSING:
                    continue
                record.state = to
                record.claimed_at = None
                moved += 1
        return moved

    def refresh_claims(self, items: Sequence[Item]) -> int:
        claimed = set(CLAIMED_STATE.values())
        refreshed = 0
        with self._lock:
            now = self._now()
            for item in items:
                record = self._records.get(_key(item.invoice_id, item.line_no))
                if record is None or record.state not in claimed:
                    continue
                record.claimed_at = now
                refreshed += 1
        return refreshed

    def all_records(self) -> Iterator[_Record]:
        with self._lock:
            return iter(list(self._records.values()))

    def find_stuck(self, older_than: timedelta, *, states: Sequence[ItemState] = ()) -> list[Item]:
        cutoff = self._now() - older_than
        wanted = set(states) if states else set(CLAIMED_STATE.values())
        with self._lock:
            return [
                r.item
                for r in self._records.values()
                if r.state in wanted
                and r.state not in TERMINAL_STATES
                and r.claimed_at is not None
                and r.claimed_at <= cutoff
            ]

    def requeue(self, item: Item, *, max_retries: int) -> ItemState:
        with self._lock:
            record = self._records.get(_key(item.invoice_id, item.line_no))
            if record is None:
                return ItemState.FAILED
            if record.state not in set(CLAIMED_STATE.values()):
                return record.state

            record.retry_count += 1
            record.claimed_at = None
            record.state = (
                ItemState.FAILED if record.retry_count > max_retries else ItemState.PENDING
            )
            return record.state

    def purge(
        self,
        before: datetime,
        *,
        states: Sequence[ItemState] = (),
        limit: int | None = None,
        dry_run: bool = False,
    ) -> PurgeOutcome:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        allowed = set(states) if states else set(TERMINAL_STATES)
        allowed &= TERMINAL_STATES
        with self._lock:
            candidates = [
                (key, record)
                for key, record in self._records.items()
                if record.state in allowed and self._finished_before(record, before)
            ]
            candidates.sort(key=lambda pair: self._finished_at(pair[1]))

            doomed = []
            retained_unexported = 0
            for key, record in candidates:
                if self._owes_export(record):
                    retained_unexported += 1
                    continue
                doomed.append(key)
                if limit is not None and len(doomed) >= limit:
                    break

            if not dry_run:
                for key in doomed:
                    del self._records[key]

            return PurgeOutcome(deleted=len(doomed), retained_unexported=retained_unexported)

    @staticmethod
    def _finished_at(record: _Record) -> datetime:
        return record.finalized_at or record.arrived_at  # type: ignore[return-value]

    @staticmethod
    def _finished_before(record: _Record, before: datetime) -> bool:
        return InMemoryItemStore._finished_at(record) < before

    @staticmethod
    def _owed_new(record: _Record) -> bool:
        return record.exported_at is None

    @staticmethod
    def _owed_review(record: _Record) -> bool:
        return (
            record.review is not None
            and record.exported_at is not None
            and record.review.at > record.exported_at
        )

    @staticmethod
    def _owes_export(record: _Record) -> bool:
        return record.finalized_at is not None and (
            InMemoryItemStore._owed_new(record) or InMemoryItemStore._owed_review(record)
        )

    @staticmethod
    def _export_key(record: _Record) -> ExportCursor:
        return (record.finalized_at, record.id)  # type: ignore[return-value]

    def unexported(self, limit: int, *, after: ExportCursor | None = None) -> UnexportedBatch:
        with self._lock:
            finished = [
                record
                for record in self._records.values()
                if record.state in TERMINAL_STATES and self._owes_export(record)
            ]
            reviewed = sorted(
                (r for r in finished if self._owed_review(r)),
                key=lambda r: (r.exported_at, r.id),
            )
            new = sorted(
                (
                    r
                    for r in finished
                    if self._owed_new(r) and (after is None or self._export_key(r) > after)
                ),
                key=self._export_key,
            )
            chosen = (reviewed + new)[: max(limit, 0)]
            last_new = [r for r in chosen if self._owed_new(r)]
            return UnexportedBatch(
                results=[replace(_current_result(r), tier_predictions={}) for r in chosen],
                cursor=self._export_key(last_new[-1]) if last_new else None,
            )

    def mark_exported(
        self,
        refs: Sequence[tuple[str, int]],
        *,
        at: datetime,
        offered: Sequence[ItemState] | None = None,
    ) -> int:
        pairs = list(refs)
        states = list(offered) if offered is not None else [None] * len(pairs)
        if len(states) != len(pairs):
            raise ValueError(f"offered names {len(states)} states for {len(pairs)} refs")
        marked = 0
        with self._lock:
            for (invoice_id, line_no), state in zip(pairs, states, strict=True):
                record = self._records.get(_key(invoice_id, line_no))
                if record is None or (state is not None and record.state is not state):
                    continue
                record.exported_at = at
                marked += 1
        return marked

    def record_review(
        self,
        invoice_id: str,
        line_no: int,
        *,
        category: str | None = None,
        out_of_scope_reason: str | None = None,
        by: str,
        at: datetime,
        note: str | None = None,
    ) -> bool:
        check_one_decision(category, out_of_scope_reason)
        accepted_from = REVIEWABLE_STATES if category is not None else RULABLE_OUT_OF_SCOPE_STATES
        with self._lock:
            record = self._records.get(_key(invoice_id, line_no))
            if record is None or record.state not in accepted_from:
                return False
            record.review = Review(
                category=category, by=by, at=at, note=note, out_of_scope_reason=out_of_scope_reason
            )
            record.state = ItemState.REVIEWED if category is not None else ItemState.OUT_OF_SCOPE
            return True

    def review_queue(
        self, limit: int, *, bands: Sequence[str] | None = None
    ) -> Sequence[ClassificationResult]:
        with self._lock:
            candidates = [
                _current_result(record)
                for record in self._records.values()
                if record.state is ItemState.LOW_CONFIDENCE
                and (
                    bands is None
                    or (
                        record.result.thresholds is not None  # type: ignore[union-attr]
                        and record.result.thresholds.band_id in bands  # type: ignore[union-attr]
                    )
                )
            ]
        candidates.sort(
            key=lambda r: (
                r.item.line_value is not None,
                -(r.item.line_value or 0),
                r.item.invoice_id,
                r.item.line_no,
            )
        )
        queued = candidates[:limit]
        predictions = self.tier_predictions([r.item for r in queued])
        return [
            replace(
                r, tier_predictions=predictions.get(_key(r.item.invoice_id, r.item.line_no), {})
            )
            for r in queued
        ]

    def pending_reviews(self, limit: int) -> Sequence[ClassificationResult]:
        with self._lock:
            harvested = {example["item_key"] for example in self._examples}
            candidates = []
            for record in self._records.values():
                if record.state is not ItemState.REVIEWED:
                    continue
                key = _key(record.item.invoice_id, record.item.line_no)
                if key in harvested:
                    continue
                candidates.append(record)
            candidates.sort(key=lambda r: r.review.at)  # type: ignore[union-attr]
            return [_current_result(record) for record in candidates[:limit]]

    def has_pending(self) -> bool:
        with self._lock:
            return any(r.state is ItemState.PENDING for r in self._records.values())

    def has_awaiting_tier3(self) -> bool:
        with self._lock:
            return any(r.state is ItemState.AWAITING_TIER3 for r in self._records.values())

    def has_unexported(self) -> bool:
        with self._lock:
            return any(
                r.state in TERMINAL_STATES and self._owes_export(r) for r in self._records.values()
            )

    def has_pending_reviews(self) -> bool:
        return bool(self.pending_reviews(1))

    def record_examples(
        self, results: Sequence[ClassificationResult], *, source: str, taxonomy_version: str
    ) -> int:
        recorded = 0
        with self._lock:
            held = {example["item_key"] for example in self._examples}
            for result in results:
                if result.review is None or result.review.category is None:
                    continue
                key = _key(result.item.invoice_id, result.item.line_no)
                if key in held:
                    continue
                record = self._records.get(key)
                self._examples.append(
                    {
                        "item_key": key,
                        "normalized_description": (
                            record.normalized_description if record else result.item.description
                        ),
                        "final_category": result.review.category,
                        "taxonomy_version": taxonomy_version,
                        "source": source,
                        "reviewer": result.review.by,
                        "reviewed_at": result.review.at,
                        "notes": result.review.note,
                    }
                )
                held.add(key)
                recorded += 1
        return recorded

    def example_count(self) -> int:
        with self._lock:
            return len(self._examples)

    def example_categories(self) -> list[str]:
        with self._lock:
            return [example["final_category"] for example in self._examples]

    def example_taxonomy_versions(self) -> list[str]:
        with self._lock:
            return [example["taxonomy_version"] for example in self._examples]

    def __len__(self) -> int:
        return len(self._records)
