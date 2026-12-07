from __future__ import annotations

from collections.abc import Mapping

from einvoice.types import Item

ITEM_COLUMNS: tuple[str, ...] = (
    "invoice_id",
    "line_no",
    "description",
    "line_value",
    "currency",
    "context",
    "arrived_at",
)

ITEM_COLUMNS_SQL = ", ".join(ITEM_COLUMNS)


def row_to_item(row: Mapping) -> Item:
    return Item(
        invoice_id=row["invoice_id"],
        line_no=row["line_no"],
        description=row["description"],
        line_value=row["line_value"],
        currency=row["currency"],
        context=dict(row["context"] or {}),
        arrived_at=row.get("arrived_at"),
    )
