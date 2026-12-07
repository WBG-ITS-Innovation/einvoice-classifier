from __future__ import annotations

from collections.abc import Sequence

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase
from einvoice.ports import CLAIMED_STATE, check_release_target
from einvoice.types import Item, ItemState


class _Tier3Mixin(_ItemStoreBase):
    def release_claims(self, items: Sequence[Item], *, to: ItemState) -> int:
        check_release_target(to)
        if not items:
            return 0
        with transaction(self._pool) as conn:
            cursor = conn.execute(
                """
                UPDATE invoice_items i SET state = %s, processing_started_at = NULL
                FROM (
                    SELECT unnest(%s::text[]) AS invoice_id, unnest(%s::int[]) AS line_no
                ) AS refs
                WHERE i.invoice_id = refs.invoice_id AND i.line_no = refs.line_no
                  AND i.state = %s
                """,
                (
                    ItemState.AWAITING_TIER3.value,
                    [item.invoice_id for item in items],
                    [item.line_no for item in items],
                    ItemState.TIER3_PROCESSING.value,
                ),
            )
            return cursor.rowcount

    def refresh_claims(self, items: Sequence[Item]) -> int:
        if not items:
            return 0
        items = sorted(items, key=lambda item: (item.invoice_id, item.line_no))
        with transaction(self._pool) as conn:
            cursor = conn.execute(
                """
                UPDATE invoice_items i SET processing_started_at = now()
                FROM (
                    SELECT unnest(%s::text[]) AS invoice_id, unnest(%s::int[]) AS line_no
                ) AS refs
                WHERE i.invoice_id = refs.invoice_id AND i.line_no = refs.line_no
                  AND i.state = ANY(%s)
                """,
                (
                    [item.invoice_id for item in items],
                    [item.line_no for item in items],
                    [s.value for s in CLAIMED_STATE.values()],
                ),
            )
            return cursor.rowcount

    def has_awaiting_tier3(self) -> bool:
        return self._exists(
            "SELECT EXISTS (SELECT 1 FROM invoice_items WHERE state = 'AWAITING_TIER3')"
        )
