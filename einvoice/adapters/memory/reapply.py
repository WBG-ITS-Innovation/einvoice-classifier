from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from einvoice.types import HeldBatch, HeldItem, ItemState, Prediction, Resettlement

if TYPE_CHECKING:
    from einvoice.adapters.memory.items import _Record


class _ReapplyMixin:
    _records: dict[tuple[str, int], _Record]
    _lock: threading.Lock
    _now: Callable[[], datetime]

    @staticmethod
    def _held(record: _Record) -> bool:
        return (
            record.state is ItemState.LOW_CONFIDENCE
            and record.review is None
            and record.result is not None
        )

    @staticmethod
    def _latest_by_tier(record: _Record) -> tuple[dict[str, list[Prediction]], dict[str, str]]:
        latest: dict[str, int] = {}
        for entry in record.predictions:
            latest[entry["tier"]] = max(latest.get(entry["tier"], 0), entry["attempt"])
        predictions = {
            entry["tier"]: list(entry["predictions"])
            for entry in record.predictions
            if entry["attempt"] == latest[entry["tier"]]
        }
        versions = {
            tier: version
            for (tier, attempt), version in record.prediction_versions.items()
            if latest.get(tier) == attempt
        }
        return predictions, versions

    def held_low_confidence(self, limit: int, *, after: str | None = None) -> HeldBatch:
        with self._lock:
            held = sorted(
                (
                    r
                    for r in self._records.values()
                    if self._held(r) and (after is None or r.id > after)
                ),
                key=lambda r: r.id,
            )[: max(limit, 0)]
            items = []
            for record in held:
                predictions, versions = self._latest_by_tier(record)
                items.append(
                    HeldItem(
                        item=record.item,
                        thresholds=record.result.thresholds,  # type: ignore[union-attr]
                        tier_predictions=predictions,
                        model_versions=versions,
                    )
                )
            return HeldBatch(items=items, cursor=held[-1].id if held else None)

    def resettle(self, changes: Sequence[Resettlement]) -> list[tuple[str, int]]:
        moved: list[tuple[str, int]] = []
        with self._lock:
            for change in changes:
                record = self._records.get((change.invoice_id, change.line_no))
                if record is None or not self._held(record):
                    continue
                record.result = replace(
                    record.result,  # type: ignore[type-var]
                    state=ItemState.DONE,
                    final_category=change.category,
                    final_confidence=change.confidence,
                    final_source=change.source,
                    thresholds=change.thresholds,
                )
                record.state = ItemState.DONE
                record.finalized_at = self._now()
                record.exported_at = None
                for entry in record.predictions:
                    entry["escalated"] = change.source != entry["tier"]
                moved.append((change.invoice_id, change.line_no))
        return moved
