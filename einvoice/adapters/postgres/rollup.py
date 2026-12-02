from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from psycopg.errors import DeadlockDetected

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.locks import lock_key

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

FOLD_LOCK = "metrics-fold"

DEADLOCK_ATTEMPTS = 5

_FOLD_SQL = """
    WITH moved AS (
        DELETE FROM metric_deltas
        RETURNING metric, hour, key, items, total, last_seen
    ),
    folded AS (
        INSERT INTO metric_rollup AS r (metric, hour, key, items, total, last_seen)
        SELECT metric, metric_bucket(hour), key, sum(items), sum(total), max(last_seen)
          FROM moved
         GROUP BY 1, 2, 3
        ON CONFLICT (metric, hour, key) DO UPDATE SET
            items = r.items + EXCLUDED.items,
            total = r.total + EXCLUDED.total,
            last_seen = GREATEST(r.last_seen, EXCLUDED.last_seen)
        RETURNING r.metric, r.hour, r.items
    )
    SELECT (SELECT count(*) FROM moved),
           ARRAY(SELECT metric FROM folded WHERE items = 0),
           ARRAY(SELECT hour FROM folded WHERE items = 0)
"""

_DROP_EMPTY_SQL = """
    DELETE FROM metric_rollup r
     USING unnest(%s::text[], %s::timestamptz[]) AS emptied(metric, hour)
     WHERE r.metric = emptied.metric AND r.hour = emptied.hour AND r.items = 0
"""

_COMPACT_SQL = """
    WITH aged AS (
        DELETE FROM metric_rollup
         WHERE hour < date_trunc('day', now() - metric_hourly_horizon(), 'UTC')
           AND (hour AT TIME ZONE 'UTC')::time <> '00:00'
        RETURNING metric, hour, key, items, total, last_seen
    )
    INSERT INTO metric_rollup AS r (metric, hour, key, items, total, last_seen)
    SELECT metric, date_trunc('day', hour, 'UTC'), key, sum(items), sum(total), max(last_seen)
      FROM aged
     GROUP BY 1, 2, 3
    ON CONFLICT (metric, hour, key) DO UPDATE SET
        items = r.items + EXCLUDED.items,
        total = r.total + EXCLUDED.total,
        last_seen = GREATEST(r.last_seen, EXCLUDED.last_seen)
"""


def fold_metric_deltas(pool: ConnectionPool) -> int:
    with transaction(pool) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key(FOLD_LOCK),))
        conn.execute(_COMPACT_SQL)
        [(moved, metrics, hours)] = conn.execute(_FOLD_SQL).fetchall()
        if metrics:
            conn.execute(_DROP_EMPTY_SQL, (metrics, hours))
    return int(moved)


_UNSET_ESCALATED_SQL = """
    SELECT min(id), max(id), count(*) FROM predictions_log WHERE escalated IS NULL
"""

_STORE_ESCALATED_SQL = """
    UPDATE predictions_log p
       SET escalated = metric_escalated(i.final_source, p.tier)
      FROM invoice_items i
     WHERE i.id = p.item_id
       AND p.id >= %s AND p.id < %s
       AND p.escalated IS NULL
"""


@dataclass(frozen=True)
class UnsetEscalated:
    first_id: int | None
    last_id: int | None
    count: int


@dataclass(frozen=True)
class EscalatedChunk:
    first_id: int
    last_id: int
    stored: int


def unset_escalated(pool: ConnectionPool) -> UnsetEscalated:
    with pool.connection() as conn:
        [(first, last, count)] = conn.execute(_UNSET_ESCALATED_SQL).fetchall()
    return UnsetEscalated(first_id=first, last_id=last, count=int(count))


def _store_escalated(pool: ConnectionPool, low: int, high: int) -> int:
    attempt = 1
    while True:
        try:
            with transaction(pool) as conn:
                return conn.execute(_STORE_ESCALATED_SQL, (low, high)).rowcount
        except DeadlockDetected:
            if attempt >= DEADLOCK_ATTEMPTS:
                raise
            attempt += 1


def backfill_escalated(
    pool: ConnectionPool, unset: UnsetEscalated, *, chunk: int
) -> Iterator[EscalatedChunk]:
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    if unset.first_id is None or unset.last_id is None:
        return
    for low in range(unset.first_id, unset.last_id + 1, chunk):
        high = min(low + chunk, unset.last_id + 1)
        yield EscalatedChunk(
            first_id=low, last_id=high - 1, stored=_store_escalated(pool, low, high)
        )
