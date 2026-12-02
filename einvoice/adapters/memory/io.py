from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from einvoice.sinks import to_row
from einvoice.types import ClassificationResult, WriteReceipt


class InMemoryOutputSink:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, int], dict[str, Any]] = {}

    def write(self, results: Iterable[ClassificationResult]) -> WriteReceipt:
        written = 0
        staged = dict(self.rows)
        for result in results:
            staged[(result.item.invoice_id, result.item.line_no)] = to_row(result)
            written += 1
        self.rows = staged
        return WriteReceipt(written=written, sink="memory")

    def supports_partial_results(self) -> bool:
        return True
