from __future__ import annotations

import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from einvoice import retention
from einvoice.types import PurgeOutcome, PurgeRecord

if TYPE_CHECKING:
    from einvoice.adapters.postgres.retention import PostgresRetention
    from einvoice.ports import AuditLog, CommandLog, ItemStore, RetentionLog
    from einvoice.types import ItemState

DEFAULT_PURGE_CHUNK = 10_000

MAX_PURGE_CHUNKS = 10_000

_TABLE_TARGETS = frozenset({"invoice_landing", "classified_items_output"})


@dataclass(frozen=True)
class PurgeTargetReport:
    target: str
    retention: timedelta
    cutoff: datetime
    deleted: int
    retained: int
    chunks: int


@dataclass(frozen=True)
class PurgeReport:
    run_id: str
    dry_run: bool
    targets: tuple[PurgeTargetReport, ...]
    recorded: bool = True

    @property
    def deleted(self) -> int:
        return sum(t.deleted for t in self.targets)


class PurgeChunkBoundExceeded(RuntimeError): ...


def _purge_outcome_parts(outcome: PurgeOutcome | int) -> tuple[int, int]:
    if isinstance(outcome, PurgeOutcome):
        return outcome.deleted, outcome.retained_unexported
    return outcome, 0


def _drain(
    fn: Callable[..., PurgeOutcome | int],
    before: datetime,
    *,
    chunk: int,
    dry_run: bool,
    target: str,
) -> tuple[int, int, int]:
    if dry_run:
        deleted, retained = _purge_outcome_parts(fn(before, limit=None, dry_run=True))
        chunks = deleted // chunk + 1
        if chunks > MAX_PURGE_CHUNKS:
            raise PurgeChunkBoundExceeded(
                f"purge target {target!r} would need {chunks} chunks of {chunk} "
                f"to drain {deleted} rows, over the bound of {MAX_PURGE_CHUNKS}"
            )
        return deleted, retained, chunks

    deleted = 0
    retained = 0
    chunks = 0
    while True:
        chunks += 1
        got, retained = _purge_outcome_parts(fn(before, limit=chunk, dry_run=False))
        deleted += got
        if got < chunk:
            break
        if chunks >= MAX_PURGE_CHUNKS:
            raise PurgeChunkBoundExceeded(
                f"purge target {target!r} did not drain within {chunks} chunks of {chunk}"
            )
    return deleted, retained, chunks


def _purge_fn(
    target: str,
    *,
    store: ItemStore,
    tables: PostgresRetention | None,
    audit_log: AuditLog,
    command_log: CommandLog,
) -> Callable[..., PurgeOutcome | int]:
    if target == "invoice_landing":
        return tables.purge_landing  # type: ignore[union-attr]
    if target == "classified_items_output":
        return tables.purge_output  # type: ignore[union-attr]
    if target == "audit_entries":
        return audit_log.purge
    if target == "command_runs":
        return command_log.purge
    state: ItemState = retention.item_state(target)  # type: ignore[assignment]
    return lambda before, *, limit=None, dry_run=False: store.purge(
        before, states=[state], limit=limit, dry_run=dry_run
    )


def purge_once(
    store: ItemStore,
    audit_log: AuditLog,
    command_log: CommandLog,
    retention_log: RetentionLog,
    *,
    policy: retention.RetentionPolicy,
    tables: PostgresRetention | None = None,
    targets: Sequence[str] = (),
    chunk: int = DEFAULT_PURGE_CHUNK,
    dry_run: bool = False,
    now: Callable[[], datetime] | None = None,
) -> PurgeReport:
    wanted = set(targets) if targets else set(retention.TARGETS)
    unknown = sorted(wanted - set(retention.TARGETS))
    if unknown:
        raise ValueError(
            f"unknown purge target(s) {unknown}; expected one of {list(retention.TARGETS)}"
        )

    instant = now() if now is not None else datetime.now(UTC)
    run_id = str(uuid.uuid4())

    ordered = [
        t
        for t in retention.TARGETS
        if t in wanted and (tables is not None or t not in _TABLE_TARGETS)
    ]

    target_reports: list[PurgeTargetReport] = []
    purge_records: list[PurgeRecord] = []
    for target in ordered:
        cutoff = policy.cutoff(target, instant)
        fn = _purge_fn(
            target, store=store, tables=tables, audit_log=audit_log, command_log=command_log
        )
        try:
            deleted, retained, chunks = _drain(
                fn, cutoff, chunk=chunk, dry_run=dry_run, target=target
            )
        except PurgeChunkBoundExceeded:
            if not dry_run and purge_records:
                try:
                    retention_log.record(purge_records)
                except Exception as exc:  # noqa: BLE001 - the raise below is
                    print(
                        f"warning: could not record purge run {run_id}: {exc}",
                        file=sys.stderr,
                    )
            raise
        target_reports.append(
            PurgeTargetReport(
                target=target,
                retention=policy.windows[target],
                cutoff=cutoff,
                deleted=deleted,
                retained=retained,
                chunks=chunks,
            )
        )
        if not dry_run:
            purge_records.append(
                PurgeRecord(
                    run_id=run_id,
                    target=target,
                    retention=policy.windows[target],
                    cutoff=cutoff,
                    deleted=deleted,
                    retained=retained,
                    chunks=chunks,
                )
            )

    recorded = True
    if purge_records:
        try:
            retention_log.record(purge_records)
        except Exception as exc:  # noqa: BLE001 - this run's own outcome must
            print(f"warning: could not record purge run {run_id}: {exc}", file=sys.stderr)
            recorded = False

    return PurgeReport(
        run_id=run_id,
        dry_run=dry_run,
        targets=tuple(target_reports),
        recorded=recorded,
    )
