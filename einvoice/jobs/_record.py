from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from einvoice.ports import StoreUnavailable

if TYPE_CHECKING:
    from einvoice.ports import ItemStore
    from einvoice.types import ClassificationResult


def record_chunk(
    store: ItemStore, results: Sequence[ClassificationResult]
) -> tuple[list[ClassificationResult], Exception | None]:
    try:
        store.record_results(results)
    except StoreUnavailable:
        raise
    except Exception:  # noqa: BLE001 - retried one result at a time, so only a bad row stays claimed
        written: list[ClassificationResult] = []
        first: Exception | None = None
        for result in results:
            try:
                store.record_result(result)
            except Exception as exc:  # noqa: BLE001 - per-item containment
                first = first or exc
            else:
                written.append(result)
        return written, first
    return list(results), None
