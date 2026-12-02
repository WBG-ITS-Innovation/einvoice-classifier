from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy

from labeling.allocation import Allocation
from labeling.io import _atomic_write, _rows, _write_jsonl
from labeling.keys import KeyedItem
from labeling.sample import stratified
from labeling.slices import _require_grouped


def write_lines(path: Path | str, items: Sequence[KeyedItem]) -> int:
    for item in items:
        if "\r\n" in item.representative:
            raise ValueError(
                f"key {item.key!r} has a CRLF in its representative; the scorer would split it into two rows"
            )
    with _atomic_write(path, "w", encoding="utf-8", newline="") as handle:
        for item in items:
            handle.write(item.representative + "\r\n")
    return len(items)


def strata_from_scores(scored_csv: Path | str, items: Sequence[KeyedItem]) -> dict[str, str | None]:
    strata: dict[str, str | None] = {}
    count = 0
    with open(scored_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row_id = int(row["row_id"])
            if row_id >= len(items):
                raise ValueError(f"row {row_id} is past the pool's {len(items)} rows")
            item = items[row_id]
            if row["description"] != item.representative:
                raise ValueError(
                    f"row {row_id} scored {row['description']!r} but the pool's row {row_id} is {item.representative!r}"
                )
            strata[item.key] = row["top_category"] or None
            count += 1
    if count != len(items):
        raise ValueError(f"scored {count} rows for a pool of {len(items)}")
    return strata


def write_strata(path: Path | str, strata: Mapping[str, str | None]) -> int:
    return _write_jsonl(path, ({"key": key, "stratum": stratum} for key, stratum in strata.items()))


def read_strata(path: Path | str) -> dict[str, str | None]:
    return {row["key"]: row["stratum"] for _number, row in _rows(path)}


def stratum_orders(
    items: Sequence[KeyedItem],
    groups: Mapping[str, int],
    strata: Mapping[str, str | None],
    seed: int,
) -> dict[str, list[KeyedItem]]:
    _require_grouped((item.key for item in items), groups)
    members: dict[str, list[KeyedItem]] = defaultdict(list)
    for item in items:
        if item.key not in strata:
            raise ValueError(f"key {item.key!r} has no stratum; re-run stratify over this pool")
        stratum = strata[item.key]
        if stratum is not None:
            members[stratum].append(item)
    orders = {}
    for stratum in sorted(members):
        bucket = members[stratum]
        ids = numpy.asarray([groups[item.key] for item in bucket], dtype=numpy.int64)
        orders[stratum] = stratified(bucket, ids, len(bucket), seed)
    return orders


def take(orders: Mapping[str, list[KeyedItem]], allocation: Allocation) -> list[KeyedItem]:
    drawn: list[KeyedItem] = []
    for stratum in sorted(allocation.quotas):
        quota = allocation.quotas[stratum]
        if quota:
            drawn.extend(orders[stratum][:quota])
    return drawn
