from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from labeling.normalize import LABELING


@dataclass(frozen=True)
class KeyedItem:
    key: str
    representative: str
    raw_count: int


def key_corpus(rows: Iterable[str]) -> list[KeyedItem]:
    counts: Counter[str] = Counter()
    representative: dict[str, str] = {}
    for raw in rows:
        text = raw.strip()
        if not text:
            continue
        key = LABELING.apply(text)
        counts[key] += 1
        representative.setdefault(key, text)
    return [
        KeyedItem(key=key, representative=representative[key], raw_count=count)
        for key, count in counts.most_common()
    ]
