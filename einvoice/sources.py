from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from einvoice.types import Item

DEFAULT_COLUMN_MAP = {
    "invoice_id": "invoice_id",
    "line_no": "line_no",
    "description": "description",
    "line_value": "line_value",
    "currency": "currency",
}

DEFAULT_CONTEXT_COLUMNS = (
    "seller_activity_code",
    "seller_activity_description",
    "buyer_activity_code",
    "transaction_date",
)


def _to_decimal(raw: object) -> Decimal | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return Decimal(str(raw).strip())
    except (InvalidOperation, ValueError):
        return None


@dataclass
class FileDataSource:
    path: str
    column_map: dict[str, str] | None = None
    context_columns: tuple[str, ...] = DEFAULT_CONTEXT_COLUMNS
    limit: int | None = None

    def __post_init__(self) -> None:
        self._map = {**DEFAULT_COLUMN_MAP, **(self.column_map or {})}

    def _rows(self) -> Iterator[dict]:
        suffix = Path(self.path).suffix.lower()
        if suffix == ".jsonl":
            with open(self.path, encoding="utf-8-sig") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        else:
            with open(self.path, encoding="utf-8-sig", newline="") as handle:
                yield from csv.DictReader(handle)

    def fetch(self) -> Iterator[Item]:
        arrived_at = datetime.now(UTC)
        for index, row in enumerate(self._rows()):
            if self.limit is not None and index >= self.limit:
                return

            description = row.get(self._map["description"])
            if description is None:
                raise ValueError(
                    f"{self.path}: row {index} has no "
                    f"{self._map['description']!r} column; available: {sorted(row)}"
                )

            context = {
                key: row[key]
                for key in self.context_columns
                if key in row and str(row[key]).strip() != ""
            }

            raw_line_no = row.get(self._map["line_no"])
            try:
                line_no = int(raw_line_no) if raw_line_no not in (None, "") else index
            except (TypeError, ValueError):
                line_no = index

            yield Item(
                invoice_id=str(row.get(self._map["invoice_id"]) or f"row-{index}"),
                line_no=line_no,
                description=str(description),
                line_value=_to_decimal(row.get(self._map["line_value"])),
                currency=(row.get(self._map["currency"]) or None),
                context=context,
                arrived_at=arrived_at,
            )
