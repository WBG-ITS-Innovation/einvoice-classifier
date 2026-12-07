from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase, _row_to_result
from einvoice.adapters.postgres.items._sql import (
    _HAS_UNEXPORTED_SQL,
    _UNEXPORTED_AFTER_SQL,
    _UNEXPORTED_SQL,
)
from einvoice.types import ExportCursor, ItemState, UnexportedBatch


class _OutputMixin(_ItemStoreBase):
    def unexported(self, limit: int, *, after: ExportCursor | None = None) -> UnexportedBatch:
        params: dict[str, object] = {"limit": limit}
        sql = _UNEXPORTED_SQL
        if after is not None:
            sql = _UNEXPORTED_AFTER_SQL
            params |= {"after_at": after[0], "after_id": after[1]}
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(sql, params).fetchall()
        new = [row for row in rows if row["owed_branch"] == 1]
        cursor = (new[-1]["finalized_at"], str(new[-1]["id"])) if new else None
        return UnexportedBatch(results=[_row_to_result(row) for row in rows], cursor=cursor)

    def mark_exported(
        self,
        refs: Sequence[tuple[str, int]],
        *,
        at: datetime,
        offered: Sequence[ItemState] | None = None,
    ) -> int:
        pairs = list(refs)
        states = [s.value for s in offered] if offered is not None else [None] * len(pairs)
        if len(states) != len(pairs):
            raise ValueError(f"offered names {len(states)} states for {len(pairs)} refs")
        if not pairs:
            return 0
        invoice_ids = [invoice_id for invoice_id, _ in pairs]
        line_nos = [line_no for _, line_no in pairs]
        with transaction(self._pool) as conn:
            cursor = conn.execute(
                """
                UPDATE invoice_items i SET exported_at = %s
                FROM unnest(%s::text[], %s::int[], %s::item_state[])
                     AS refs(invoice_id, line_no, offered)
                WHERE i.invoice_id = refs.invoice_id AND i.line_no = refs.line_no
                  AND (refs.offered IS NULL OR i.state = refs.offered)
                """,
                (at, invoice_ids, line_nos, states),
            )
            return cursor.rowcount

    def has_unexported(self) -> bool:
        return self._exists(_HAS_UNEXPORTED_SQL)
