from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime
from typing import TYPE_CHECKING

from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items import POSTGRES_CAPABILITIES
from einvoice.ports import TRIGGERS, StoreCapabilities, UnknownCommandRun

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

_COLUMNS = (
    "command, arguments, actor, trigger, image_tag, "
    "started_at, finished_at, exit_status, error_message"
)


class PostgresCommandLog:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def start(self, command, *, arguments, actor, trigger, image_tag=None) -> str:
        if trigger not in TRIGGERS:
            raise ValueError(f"unknown trigger {trigger!r}; expected one of {sorted(TRIGGERS)}")
        with transaction(self._pool) as conn:
            (run_id,) = conn.execute(  # type: ignore[misc]
                """
                INSERT INTO command_runs (command, arguments, actor, trigger, image_tag)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (command, Jsonb(dict(arguments)), actor, trigger, image_tag),
            ).fetchone()
        return str(run_id)

    def finish(self, handle, *, exit_status, error_message=None) -> None:
        try:
            run_id = int(handle)
        except (TypeError, ValueError):
            raise UnknownCommandRun(f"unknown command run {handle!r}") from None
        with transaction(self._pool) as conn:
            updated = conn.execute(
                """
                UPDATE command_runs
                SET finished_at = now(), exit_status = %s, error_message = %s
                WHERE id = %s
                """,
                (exit_status, error_message, run_id),
            ).rowcount
        if not updated:
            raise UnknownCommandRun(f"unknown command run {handle!r}")

    def runs(self, command=None) -> Iterator[Mapping]:
        with self._pool.connection() as conn:
            if command is None:
                rows = conn.execute(
                    f"SELECT {_COLUMNS} FROM command_runs ORDER BY id"  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {_COLUMNS} FROM command_runs WHERE command = %s ORDER BY id",  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                    (command,),
                ).fetchall()
        return iter(
            [
                {
                    "command": row[0],
                    "arguments": row[1],
                    "actor": row[2],
                    "trigger": row[3],
                    "image_tag": row[4],
                    "started_at": row[5],
                    "finished_at": row[6],
                    "exit_status": row[7],
                    "error_message": row[8],
                }
                for row in rows
            ]
        )

    def last_finished(self, command: str, *, trigger: str | None = None) -> datetime | None:
        sql = "SELECT max(finished_at) FROM command_runs WHERE command = %s AND exit_status = 0"
        params: list = [command]
        if trigger is not None:
            sql += " AND trigger = %s"
            params.append(trigger)
        with self._pool.connection() as conn:
            (finished,) = conn.execute(sql, params).fetchone()  # type: ignore[misc]
        return finished

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with transaction(self._pool) as conn:
            if dry_run:
                return conn.execute(  # type: ignore[index]
                    """
                    SELECT count(*) FROM (
                        SELECT id FROM command_runs WHERE started_at < %s
                         ORDER BY started_at LIMIT %s
                    ) doomed
                    """,
                    (before, limit),
                ).fetchone()[0]
            return conn.execute(
                """
                DELETE FROM command_runs WHERE id IN (
                    SELECT id FROM command_runs WHERE started_at < %s
                     ORDER BY started_at LIMIT %s
                )
                """,
                (before, limit),
            ).rowcount
