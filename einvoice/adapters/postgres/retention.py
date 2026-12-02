from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items import _OWES_A_SINK_SQL, POSTGRES_CAPABILITIES
from einvoice.ports import StoreCapabilities
from einvoice.types import PurgeRecord

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

_LANDING_CANDIDATES_SQL = """
    SELECT landing_id FROM invoice_landing
     WHERE ingested_at IS NOT NULL AND loaded_at < %s
     ORDER BY loaded_at LIMIT %s
"""

_OUTPUT_CANDIDATES_SQL = f"""
    SELECT o.invoice_id, o.line_no FROM classified_items_output o
     WHERE o.finalized_at < %s
       AND NOT EXISTS (
            SELECT 1 FROM invoice_items i
             WHERE i.invoice_id = o.invoice_id AND i.line_no = o.line_no
               AND ({_OWES_A_SINK_SQL}))
     ORDER BY o.finalized_at
     LIMIT %s
"""  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter


class PostgresRetention:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def purge_landing(self, before, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with transaction(self._pool) as conn:
            if dry_run:
                return conn.execute(  # type: ignore[index]
                    f"SELECT count(*) FROM ({_LANDING_CANDIDATES_SQL}) doomed",  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                    (before, limit),
                ).fetchone()[0]
            return conn.execute(
                f"DELETE FROM invoice_landing WHERE landing_id IN ({_LANDING_CANDIDATES_SQL})",  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                (before, limit),
            ).rowcount

    def purge_output(self, before, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with transaction(self._pool) as conn:
            if dry_run:
                return conn.execute(  # type: ignore[index]
                    f"SELECT count(*) FROM ({_OUTPUT_CANDIDATES_SQL}) doomed",  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                    (before, limit),
                ).fetchone()[0]
            return conn.execute(
                "DELETE FROM classified_items_output "  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                f"WHERE (invoice_id, line_no) IN ({_OUTPUT_CANDIDATES_SQL})",
                (before, limit),
            ).rowcount


class PostgresRetentionLog:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def record(self, entries: Sequence[PurgeRecord]) -> None:
        if not entries:
            return
        with transaction(self._pool) as conn, conn.cursor() as cur:
            cur.executemany(
                """
                    INSERT INTO purge_runs
                        (run_id, target, retention, cutoff, deleted, retained, chunks)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                [
                    (
                        entry.run_id,
                        entry.target,
                        entry.retention,
                        entry.cutoff,
                        entry.deleted,
                        entry.retained,
                        entry.chunks,
                    )
                    for entry in entries
                ],
            )

    def records(self, target: str | None = None) -> Iterator[Mapping]:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            if target is None:
                rows = cur.execute(
                    """
                        SELECT run_id, target, retention, cutoff, deleted, retained,
                               chunks, occurred_at
                        FROM purge_runs ORDER BY id
                        """
                ).fetchall()
            else:
                rows = cur.execute(
                    """
                        SELECT run_id, target, retention, cutoff, deleted, retained,
                               chunks, occurred_at
                        FROM purge_runs WHERE target = %s ORDER BY id
                        """,
                    (target,),
                ).fetchall()
        return iter(rows)
