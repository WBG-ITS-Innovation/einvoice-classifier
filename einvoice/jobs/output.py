from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from einvoice.jobs._audit import _record_quietly
from einvoice.types import ABSTAINED, ExportCursor

if TYPE_CHECKING:
    from einvoice.ports import AuditLog, ItemStore, OutputSink
    from taxonomy.schema import Taxonomy


@dataclass(frozen=True)
class ExportReport:
    offered: int
    written: int
    marked: int
    sink: str
    cursor: ExportCursor | None = None


def export_once(
    store: ItemStore,
    sink: OutputSink,
    *,
    limit: int,
    after: ExportCursor | None = None,
    audit: AuditLog | None = None,
    now: Callable[[], datetime] | None = None,
) -> ExportReport:
    if not sink.supports_partial_results():
        raise ValueError(
            "this job writes in batches, so it needs a sink whose "
            "supports_partial_results() is True; the one given replaces its "
            "contents on every call and would keep only the last batch"
        )

    batch = store.unexported(limit, after=after)
    results = list(batch.results)
    if results:
        receipt = sink.write(results)
        at = now() if now is not None else datetime.now(UTC)
        marked = store.mark_exported(
            [(r.item.invoice_id, r.item.line_no) for r in results],
            at=at,
            offered=[r.state for r in results],
        )
        report = ExportReport(
            offered=len(results),
            written=receipt.written,
            marked=marked,
            sink=receipt.sink,
            cursor=batch.cursor,
        )
        parts = {part.sink: part.written for part in receipt.parts}
    else:
        report = ExportReport(offered=0, written=0, marked=0, sink="")
        parts = {}

    if audit is not None:
        _record_quietly(
            audit,
            "export_run",
            {
                "offered": report.offered,
                "written": report.written,
                "marked": report.marked,
                "sink": report.sink,
                "parts": parts,
            },
        )
    return report


class ExportDrain:
    def __init__(self) -> None:
        self.cursor: ExportCursor | None = None

    def run(
        self,
        store: ItemStore,
        sink: OutputSink,
        *,
        limit: int,
        audit: AuditLog | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> ExportReport:
        report = export_once(store, sink, limit=limit, after=self.cursor, audit=audit, now=now)
        if report.offered == 0 and self.cursor is not None:
            self.cursor = None
            report = export_once(store, sink, limit=limit, audit=audit, now=now)
        if report.offered < limit:
            self.cursor = None
        elif report.cursor is not None:
            self.cursor = report.cursor
        return report


@dataclass(frozen=True)
class HarvestReport:
    offered: int
    recorded: int
    rejected: int


def harvest_reviews_once(
    store: ItemStore, taxonomy: Taxonomy, *, limit: int, audit: AuditLog | None = None
) -> HarvestReport:
    known = taxonomy.by_id()
    offered = list(store.pending_reviews(limit))
    valid = [
        r
        for r in offered
        if r.review is not None and r.review.category in known and r.review.category != ABSTAINED
    ]
    rejected = len(offered) - len(valid)
    recorded = (
        store.record_examples(valid, source="review", taxonomy_version=taxonomy.version)
        if valid
        else 0
    )
    report = HarvestReport(offered=len(offered), recorded=recorded, rejected=rejected)
    if audit is not None:
        _record_quietly(
            audit,
            "review_harvest",
            {
                "offered": report.offered,
                "recorded": report.recorded,
                "rejected": report.rejected,
                "taxonomy_version": taxonomy.version,
            },
        )
    return report
