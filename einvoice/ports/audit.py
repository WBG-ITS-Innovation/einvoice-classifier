from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from einvoice.ports.capabilities import StoreCapabilities
from einvoice.types import PurgeRecord


@runtime_checkable
class AuditLog(Protocol):
    """Append-only operational history: janitor runs, cache invalidations, and
    whatever other operational event a caller wants recorded under a new kind.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def record(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append one entry of the given kind.

        **Append-only**: entries must never be updated or removed except by an
        explicit retention purge. Must not be lossy under concurrency - two
        writers must both land, since a dropped entry is undetectable.

        Must not raise on an unrecognised `kind`; new event types should be
        recordable without a schema change to this port.
        """
        ...

    def entries(self, kind: str | None = None) -> Iterator[Mapping[str, Any]]:
        """Yield recorded entries, oldest first, optionally filtered by kind."""
        ...

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        """Remove entries recorded before `before`, returning how many.

        The one exception `record` names to append-only.

        Must apply to every kind alike. `record` accepts an unrecognised kind by
        contract, so the set of kinds is open, and an implementation that
        exempts one leaves that kind growing with nothing reporting it - any
        enumeration of the kinds is behind the code that writes them.

        `limit`, `dry_run`, the oldest-first obligation on a limited call, and
        the refusal of a non-positive `limit` carry the meanings
        `ItemStore.purge` gives them.
        """
        ...


#: The three things that can start a command. A value outside this set is caller
#: misuse: the scheduler-versus-human split is what the audit is read by, and
#: `worker` marks a job the long-running worker ran on its own initiative.
TRIGGERS = frozenset({"scheduler", "human", "worker"})


@runtime_checkable
class CommandLog(Protocol):
    """The record of every CLI invocation, scheduled or human.

    A containerized deployment leaves no shell history, so without a record here
    operator actions are invisible.

    Separate from `AuditLog` because a run is opened before the work and closed
    after it: two writes to one record, which an append-only log may not do.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def start(
        self,
        command: str,
        *,
        arguments: Mapping[str, Any],
        actor: str,
        trigger: str,
        image_tag: str | None = None,
    ) -> str:
        """Open a run record and return an opaque handle to close it with.

        **Must be durable before returning.** A command that dies without calling
        `finish` leaves an open row, and that row is the only evidence it ran at
        all - so the write may not wait on the caller's own transaction, which a
        failing command rolls back.

        Must return a handle distinct from every other open or closed run, since
        two callers sharing one would have the first's outcome overwritten by the
        second's.

        Must accept any `command` string: a new command may not require a change
        here. `trigger` must be a member of `TRIGGERS`; anything else is caller
        misuse and raises `ValueError` before the store is touched.

        May assume `arguments` carries no secret: redaction is the caller's job,
        because only the caller knows which of its own options hold one.
        """
        ...

    def finish(self, handle: str, *, exit_status: int, error_message: str | None = None) -> None:
        """Close the run `handle` identifies, recording how it ended.

        Must write only the outcome - finish time, exit status, error message.
        Everything `start` recorded is the audit record and must survive
        unchanged.

        Raises `UnknownCommandRun` for a handle this log never issued - whether
        never issued or malformed, it is one condition: not one of mine. Calling
        it twice for one handle is permitted and the last write stands, so a
        caller finishing from both a normal return and an exception handler
        cannot break the record.
        """
        ...

    def runs(self, command: str | None = None) -> Iterator[Mapping[str, Any]]:
        """Recorded runs, oldest first, optionally filtered by command.

        Each mapping carries `command`, `arguments`, `actor`, `trigger`,
        `image_tag`, `started_at`, `finished_at`, `exit_status` and
        `error_message`, with `None` for the outcome fields of a run still open.
        """
        ...

    def last_finished(self, command: str, *, trigger: str | None = None) -> datetime | None:
        """When a run of `command` last finished cleanly, or None if none has.

        Cleanly means `exit_status == 0`. A run that died or failed does not
        count: a caller scheduling the next run from this answer would
        otherwise treat a failed purge as a day's retention work done.

        `trigger` restricts the answer to runs recorded under that trigger;
        None counts every run. A scheduler must filter, because a command it
        owns is also runnable by hand under a different trigger, and a manual
        run - a preview that deleted nothing included - exits zero and would
        otherwise read as that interval's scheduled work already done.

        Must answer from the log's own records, so a restarted caller reaches
        the same answer the previous process had.
        """
        ...

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        """Remove runs started before `before`, returning how many.

        The one way this log's history shrinks. `start` opens a run and
        `finish` closes one; neither ever removes a row, so purge is the only
        method that does.

        Must apply to every command alike. `start` accepts any `command`
        string by contract, so the set of commands is open, and an
        implementation that exempts one leaves that command's runs growing
        with nothing reporting it - any enumeration of the commands is behind
        the code that writes them.

        `limit`, `dry_run`, the oldest-first obligation on a limited call, and
        the refusal of a non-positive `limit` carry the meanings
        `ItemStore.purge` gives them.

        Measured on the start time, never the finish time. A run that died
        without finishing has no finish time, and that open row is the only
        evidence it ran; a cutoff on finish time would keep every such row
        forever and make the table's growth a function of the failure rate.
        """
        ...


@runtime_checkable
class RetentionLog(Protocol):
    """What each retention pass deleted, per target.

    Separate from `AuditLog` even though a purge record is append-only and
    written once, which is `AuditLog`'s exact shape: a purge deletes from the
    audit log, so a record kept there is pruned by a later run of the job that
    wrote it. The record of a deletion must outlive the shortest thing it
    records.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def record(self, entries: Sequence[PurgeRecord]) -> None:
        """Append one pass's per-target records.

        All of a pass's records land or none does, so a reader never sees a run
        that purged some targets when it purged all of them.

        Must accept any `target` string: the vocabulary belongs to the job, and
        adding a target there must not require a change here.

        Must not be lossy under concurrency.
        """
        ...

    def records(self, target: str | None = None) -> Iterator[Mapping[str, Any]]:
        """Recorded passes, oldest first, optionally filtered by target.

        Each mapping carries `run_id`, `target`, `retention`, `cutoff`,
        `deleted`, `retained`, `chunks` and `occurred_at`.
        """
        ...
