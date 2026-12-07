from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from labeling.io import _rows, _write_jsonl

DEFAULT_MAX_ROWS = 500_000

DEFAULT_FLOOR = 10


def _write_groups(path: Path | str, keys: Sequence[str], ids: Iterable[int]) -> int:
    return _write_jsonl(
        path,
        ({"key": key, "group": int(group_id)} for key, group_id in zip(keys, ids)),
    )


def _read_groups(path: Path | str) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for _number, row in _rows(path):
        mapping[row["key"]] = int(row["group"])
    return mapping
