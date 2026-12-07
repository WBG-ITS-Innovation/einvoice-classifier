from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from psycopg.errors import DeadlockDetected

from einvoice.adapters.postgres import rollup
from einvoice.adapters.postgres.rollup import (
    DEADLOCK_ATTEMPTS,
    EscalatedChunk,
    UnsetEscalated,
    backfill_escalated,
)


@dataclass
class _Stored:
    rowcount: int


@dataclass
class _Connection:
    deadlocks: dict[tuple[int, int], int]
    calls: list[tuple[int, int]] = field(default_factory=list)

    def execute(self, sql: str, params: tuple[int, int]) -> _Stored:
        self.calls.append(params)
        if self.deadlocks.get(params, 0) > 0:
            self.deadlocks[params] -= 1
            raise DeadlockDetected("deadlock detected")
        return _Stored(rowcount=params[1] - params[0])


def _faked(monkeypatch: pytest.MonkeyPatch, deadlocks: dict[tuple[int, int], int]) -> _Connection:
    conn = _Connection(deadlocks)

    @contextmanager
    def transaction(pool: Any) -> Iterator[_Connection]:
        yield conn

    monkeypatch.setattr(rollup, "transaction", transaction)
    return conn


UNSET = UnsetEscalated(first_id=1, last_id=25, count=25)


def test_a_chunk_that_deadlocks_is_retried_and_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _faked(monkeypatch, {(11, 21): 2})

    chunks = list(backfill_escalated(None, UNSET, chunk=10))  # type: ignore[arg-type]

    assert chunks == [
        EscalatedChunk(first_id=1, last_id=10, stored=10),
        EscalatedChunk(first_id=11, last_id=20, stored=10),
        EscalatedChunk(first_id=21, last_id=25, stored=5),
    ]
    assert conn.calls == [(1, 11), (11, 21), (11, 21), (11, 21), (21, 26)]


def test_a_chunk_that_keeps_deadlocking_raises_after_the_last_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _faked(monkeypatch, {(11, 21): DEADLOCK_ATTEMPTS})

    with pytest.raises(DeadlockDetected, match="deadlock detected"):
        list(backfill_escalated(None, UNSET, chunk=10))  # type: ignore[arg-type]

    assert conn.calls == [(1, 11)] + [(11, 21)] * DEADLOCK_ATTEMPTS


def test_no_unset_rows_stores_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _faked(monkeypatch, {})

    chunks = list(backfill_escalated(None, UnsetEscalated(None, None, 0), chunk=10))  # type: ignore[arg-type]

    assert chunks == []
    assert conn.calls == []
