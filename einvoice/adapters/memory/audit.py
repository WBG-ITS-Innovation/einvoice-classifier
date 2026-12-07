from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.ports import TRIGGERS, StoreCapabilities, UnknownCommandRun
from einvoice.types import PurgeRecord


class InMemoryAuditLog:
    def __init__(self, now: Callable[[], datetime] | None = None) -> None:
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def record(self, kind: str, payload: Mapping[str, Any]) -> None:
        entry = {"kind": kind, "recorded_at": self._now(), **dict(payload)}
        with self._lock:
            self._entries.append(entry)

    def entries(self, kind: str | None = None) -> Iterator[Mapping[str, Any]]:
        with self._lock:
            snapshot = list(self._entries)
        return iter([e for e in snapshot if kind is None or e["kind"] == kind])

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with self._lock:
            doomed = sorted(
                (i for i, e in enumerate(self._entries) if e["recorded_at"] < before),
                key=lambda i: self._entries[i]["recorded_at"],
            )
            if limit is not None:
                doomed = doomed[:limit]
            if not dry_run:
                for index in sorted(doomed, reverse=True):
                    del self._entries[index]
            return len(doomed)

    def __len__(self) -> int:
        return len(self._entries)


class InMemoryCommandLog:
    def __init__(self, now: Callable[[], datetime] | None = None) -> None:
        self._runs: list[dict[str, Any] | None] = []
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def start(
        self,
        command: str,
        *,
        arguments: Mapping[str, Any],
        actor: str,
        trigger: str,
        image_tag: str | None = None,
    ) -> str:
        if trigger not in TRIGGERS:
            raise ValueError(f"unknown trigger {trigger!r}; expected one of {sorted(TRIGGERS)}")
        run = {
            "command": command,
            "arguments": dict(arguments),
            "actor": actor,
            "trigger": trigger,
            "image_tag": image_tag,
            "started_at": self._now(),
            "finished_at": None,
            "exit_status": None,
            "error_message": None,
        }
        with self._lock:
            self._runs.append(run)
            return str(len(self._runs) - 1)

    def finish(self, handle: str, *, exit_status: int, error_message: str | None = None) -> None:
        with self._lock:
            try:
                index = int(handle)
                if index < 0:
                    raise IndexError
                run = self._runs[index]
                if run is None:
                    raise IndexError
            except (ValueError, IndexError):
                raise UnknownCommandRun(f"unknown command run {handle!r}") from None
            run["finished_at"] = self._now()
            run["exit_status"] = exit_status
            run["error_message"] = error_message

    def runs(self, command: str | None = None) -> Iterator[Mapping[str, Any]]:
        with self._lock:
            snapshot = [dict(r) for r in self._runs if r is not None]
        return iter([r for r in snapshot if command is None or r["command"] == command])

    def last_finished(self, command: str, *, trigger: str | None = None) -> datetime | None:
        with self._lock:
            finished = [
                r["finished_at"]
                for r in self._runs
                if r is not None
                and r["command"] == command
                and r["exit_status"] == 0
                and (trigger is None or r["trigger"] == trigger)
            ]
        return max(finished) if finished else None

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with self._lock:
            doomed = sorted(
                (i for i, r in enumerate(self._runs) if r is not None and r["started_at"] < before),
                key=lambda i: self._runs[i]["started_at"],  # type: ignore[index]
            )
            if limit is not None:
                doomed = doomed[:limit]
            if not dry_run:
                for index in doomed:
                    self._runs[index] = None
            return len(doomed)

    def __len__(self) -> int:
        return sum(1 for r in self._runs if r is not None)


class InMemoryRetentionLog:
    def __init__(self, now: Callable[[], datetime] | None = None) -> None:
        self._records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def record(self, entries: Sequence[PurgeRecord]) -> None:
        occurred_at = self._now()
        stamped = [
            {
                "run_id": entry.run_id,
                "target": entry.target,
                "retention": entry.retention,
                "cutoff": entry.cutoff,
                "deleted": entry.deleted,
                "retained": entry.retained,
                "chunks": entry.chunks,
                "occurred_at": occurred_at,
            }
            for entry in entries
        ]
        with self._lock:
            self._records.extend(stamped)

    def records(self, target: str | None = None) -> Iterator[Mapping[str, Any]]:
        with self._lock:
            snapshot = list(self._records)
        return iter([r for r in snapshot if target is None or r["target"] == target])
