from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO

from labeling.keys import KeyedItem
from labeling.routing import Outcome, Routed


@contextlib.contextmanager
def _atomic_write(path: Path | str, mode: str = "w", **kwargs) -> IO:
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    try:
        with open(tmp, mode, **kwargs) as handle:
            yield handle
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_jsonl(path: Path | str, records: Iterable[Mapping]) -> int:
    written = 0
    with _atomic_write(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def write_keyed(path: Path | str, items: Iterable[KeyedItem]) -> int:
    return _write_jsonl(
        path,
        (
            {
                "key": item.key,
                "representative": item.representative,
                "raw_count": item.raw_count,
            }
            for item in items
        ),
    )


def read_keyed(path: Path | str) -> list[KeyedItem]:
    items: list[KeyedItem] = []
    for number, row in _rows(path):
        if "outcome" in row:
            raise ValueError(
                f"{path} line {number} carries an 'outcome' field, so this is a "
                f"routed file rather than a keyed one. Run subsample to draw a "
                f"pool of pass-through keys, and pass that."
            )
        try:
            items.append(
                KeyedItem(
                    key=row["key"],
                    representative=row["representative"],
                    raw_count=row["raw_count"],
                )
            )
        except KeyError as exc:
            raise ValueError(f"{path} line {number}: missing field {exc}") from exc
    return items


def write_routed(path: Path | str, rows: Iterable[tuple[KeyedItem, Routed]]) -> int:
    return _write_jsonl(
        path,
        (
            {
                "key": item.key,
                "representative": item.representative,
                "raw_count": item.raw_count,
                "outcome": routed.outcome.value,
                "category": routed.category,
                "rule": routed.rule,
                "reason": routed.reason,
            }
            for item, routed in rows
        ),
    )


def read_routed(path: Path | str) -> list[tuple[KeyedItem, Routed]]:
    rows: list[tuple[KeyedItem, Routed]] = []
    for number, row in _rows(path):
        try:
            item = KeyedItem(
                key=row["key"],
                representative=row["representative"],
                raw_count=row["raw_count"],
            )
            routed = Routed(
                outcome=Outcome(row["outcome"]),
                category=row["category"],
                rule=row["rule"],
                reason=row.get("reason"),
            )
        except KeyError as exc:
            raise ValueError(f"{path} line {number}: missing field {exc}") from exc
        rows.append((item, routed))
    return rows


def _rows(path: Path | str):
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} line {number}: not valid JSON: {exc.msg}") from exc
