from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase
from einvoice.adapters.postgres.items._sql import _ARRIVAL_ORDER_SQL, _ORDER_BY_SQL
from einvoice.adapters.postgres.rows import ITEM_COLUMNS_SQL, row_to_item
from einvoice.normalize import is_numeric_only, normalize
from einvoice.ports import CLAIMED_STATE, ORDER_BY_KEYS
from einvoice.types import TERMINAL_STATES, Item, ItemState


def claim_candidates_sql(states: Sequence[ItemState], ordering: str) -> str:
    wanted = ", ".join(f"'{ItemState(state).value}'" for state in states)
    return f"""
        SELECT id FROM invoice_items
         WHERE state IN ({wanted})
         ORDER BY {ordering}
         LIMIT %s
         FOR UPDATE SKIP LOCKED
    """  # noqa: S608 - interpolates ItemState values and an ordering from _ORDER_BY_SQL; the limit is a bound parameter


_INSERT_ITEMS_SQL = """
    INSERT INTO invoice_items (
        invoice_id, line_no, description, normalized_description,
        is_numeric_only, line_value, currency, context, arrived_at
    )
    SELECT invoice_id, line_no, description, normalized_description,
           is_numeric_only, line_value, currency, context, COALESCE(arrived_at, now())
      FROM unnest(
            %s::text[], %s::int[], %s::text[], %s::text[],
            %s::bool[], %s::numeric[], %s::text[], %s::jsonb[], %s::timestamptz[]
           ) WITH ORDINALITY AS batch(
            invoice_id, line_no, description, normalized_description,
            is_numeric_only, line_value, currency, context, arrived_at, position
           )
     ORDER BY position
    ON CONFLICT (invoice_id, line_no) DO NOTHING
"""


class _ClaimsMixin(_ItemStoreBase):
    def insert_items(self, items: Sequence[Item]) -> int:
        if not items:
            return 0
        rows = [self._insert_row(item) for item in items]
        columns = [list(column) for column in zip(*rows, strict=True)]
        with transaction(self._pool) as conn:
            return conn.execute(_INSERT_ITEMS_SQL, columns).rowcount

    def _insert_row(self, item: Item) -> tuple[Any, ...]:
        normalized = normalize(item.description, self._normalization)
        return (
            item.invoice_id,
            item.line_no,
            item.description,
            normalized,
            is_numeric_only(normalized),
            item.line_value,
            item.currency,
            Jsonb(item.context or {}),
            item.arrived_at,
        )

    def claim_pending(
        self,
        limit: int,
        *,
        states: Sequence[ItemState] = (),
        order_by: str | None = None,
    ) -> list[Item]:
        wanted = list(states) if states else [ItemState.PENDING]
        unclaimable = set(wanted) - set(CLAIMED_STATE)
        if unclaimable:
            raise ValueError(f"states are not claimable: {sorted(unclaimable)}")
        if order_by is not None and order_by not in ORDER_BY_KEYS:
            raise ValueError(f"unsupported order_by {order_by!r}; expected one of {ORDER_BY_KEYS}")
        ordering = _ORDER_BY_SQL.get(order_by, _ARRIVAL_ORDER_SQL)

        claimed_case = " ".join(
            f"WHEN '{source.value}' THEN '{CLAIMED_STATE[source].value}'::item_state"
            for source in wanted
        )
        with transaction(self._pool) as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""
                    WITH claimed AS (
                        UPDATE invoice_items SET
                            state = CASE state {claimed_case} END,
                            processing_started_at = now()
                        WHERE id IN ({claim_candidates_sql(wanted, ordering)})
                        RETURNING {ITEM_COLUMNS_SQL}
                    )
                    SELECT {ITEM_COLUMNS_SQL} FROM claimed ORDER BY {ordering}
                    """,  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
                (limit,),
            ).fetchall()
        return [row_to_item(row) for row in rows]

    def transition(self, item: Item, *, to: ItemState, expected: ItemState) -> bool:
        with transaction(self._pool) as conn:
            cur = conn.execute(
                """
                UPDATE invoice_items SET state = %s
                WHERE invoice_id = %s AND line_no = %s AND state = %s
                """,
                (to.value, item.invoice_id, item.line_no, expected.value),
            )
            return cur.rowcount == 1

    def find_stuck(self, older_than: timedelta, *, states: Sequence[ItemState] = ()) -> list[Item]:
        wanted = [s.value for s in (states or CLAIMED_STATE.values())]
        terminal = [s.value for s in TERMINAL_STATES]
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""
                    SELECT {ITEM_COLUMNS_SQL} FROM invoice_items
                    WHERE state = ANY(%s)
                      AND state <> ALL(%s)
                      AND processing_started_at IS NOT NULL
                      AND processing_started_at <= now() - %s
                    """,  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
                (wanted, terminal, older_than),
            ).fetchall()
        return [row_to_item(row) for row in rows]

    def requeue(self, item: Item, *, max_retries: int) -> ItemState:
        with transaction(self._pool) as conn:
            row = conn.execute(
                """
                UPDATE invoice_items SET
                    retry_count = retry_count + 1,
                    processing_started_at = NULL,
                    state = CASE WHEN retry_count + 1 > %s THEN 'FAILED'::item_state
                                 ELSE 'PENDING'::item_state END
                WHERE invoice_id = %s AND line_no = %s
                  AND state = ANY(%s)
                RETURNING state
                """,
                (
                    max_retries,
                    item.invoice_id,
                    item.line_no,
                    [s.value for s in CLAIMED_STATE.values()],
                ),
            ).fetchone()
            if row is not None:
                return ItemState(row[0])

            current = conn.execute(
                "SELECT state FROM invoice_items WHERE invoice_id = %s AND line_no = %s",
                (item.invoice_id, item.line_no),
            ).fetchone()
            return ItemState(current[0]) if current else ItemState.FAILED

    def has_pending(self) -> bool:
        return self._exists("SELECT EXISTS (SELECT 1 FROM invoice_items WHERE state = 'PENDING')")
