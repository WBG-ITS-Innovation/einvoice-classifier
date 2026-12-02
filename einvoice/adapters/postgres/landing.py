from __future__ import annotations

from collections.abc import Iterator

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.rows import row_to_item
from einvoice.types import Item

_LANDING_ITEM_COLUMNS_SQL = (
    "invoice_id, line_no, description, line_value, currency, context, loaded_at AS arrived_at"
)


class InvoiceLandingDataSource:
    def __init__(self, pool, *, batch_size: int = 1000):
        self._pool = pool
        self._batch_size = batch_size

    def fetch(self) -> Iterator[Item]:
        while True:
            with (
                transaction(self._pool) as conn,
                conn.cursor(row_factory=dict_row) as cur,
            ):
                rows = cur.execute(
                    f"""
                    UPDATE invoice_landing SET ingested_at = now()
                    WHERE landing_id IN (
                        SELECT landing_id FROM invoice_landing
                        WHERE ingested_at IS NULL
                        ORDER BY landing_id
                        LIMIT %s
                        FOR UPDATE SKIP LOCKED
                    )
                    RETURNING {_LANDING_ITEM_COLUMNS_SQL}
                    """,  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                    (self._batch_size,),
                ).fetchall()
            if not rows:
                return
            for row in rows:
                yield row_to_item(row)

    def has_unconsumed(self) -> bool:
        with self._pool.connection() as conn:
            (found,) = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM invoice_landing WHERE ingested_at IS NULL)"
            ).fetchone()
        return found
