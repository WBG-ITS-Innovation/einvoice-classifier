from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING

from einvoice.cache import CachedResult, lookup_each, put_each

if TYPE_CHECKING:
    from einvoice.ports import CacheFilter


def encode(normalization: str, key: str, entry: CachedResult) -> str:
    return json.dumps(
        {
            "normalization": normalization,
            "key": key,
            "category": entry.category,
            "confidence": entry.confidence,
            "source_tier": entry.source_tier,
            "context_fingerprint": entry.context_fingerprint,
            "context_keys": list(entry.context_keys),
            "model_versions": entry.model_versions,
            "taxonomy_version": entry.taxonomy_version,
            "cached_at": entry.cached_at.isoformat() if entry.cached_at else None,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def decode(line: str) -> tuple[str, str, CachedResult | None]:
    raw = json.loads(line)
    if raw.get("deleted"):
        return raw["normalization"], raw["key"], None
    entry = CachedResult(
        category=raw["category"],
        confidence=raw["confidence"],
        source_tier=raw["source_tier"],
        context_fingerprint=raw["context_fingerprint"],
        context_keys=tuple(raw["context_keys"]),
        model_versions=dict(raw["model_versions"]),
        taxonomy_version=raw["taxonomy_version"],
        cached_at=datetime.fromisoformat(raw["cached_at"]) if raw["cached_at"] else None,
    )
    return raw["normalization"], raw["key"], entry


def _deletion(normalization: str, key: str) -> str:
    return json.dumps(
        {"deleted": True, "key": key, "normalization": normalization},
        ensure_ascii=False,
        sort_keys=True,
    )


class JournaledCache:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], CachedResult] = {}
        self._pending: list[str] = []

    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None:
        return self._entries.get((normalization, normalized_description))

    def put(self, normalized_description: str, result: CachedResult, *, normalization: str) -> None:
        self._entries[(normalization, normalized_description)] = result
        self._pending.append(encode(normalization, normalized_description, result))

    def lookup_many(
        self, normalized_descriptions: Sequence[str], *, normalization: str
    ) -> dict[str, CachedResult]:
        return lookup_each(self, normalized_descriptions, normalization=normalization)

    def put_many(self, entries: Sequence[tuple[str, CachedResult]], *, normalization: str) -> None:
        put_each(self, entries, normalization=normalization)

    def invalidate(self, filter: CacheFilter | None = None) -> int:
        doomed = [
            key
            for key, entry in self._entries.items()
            if filter is None or filter.matches(key[1], entry)
        ]
        for normalization, key in doomed:
            del self._entries[(normalization, key)]
            self._pending.append(_deletion(normalization, key))
        return len(doomed)

    def drain(self) -> list[str]:
        drained, self._pending = self._pending, []
        return drained

    def seed(self, entries: Iterable[tuple[tuple[str, str], CachedResult]]) -> None:
        self._entries.update(entries)

    def apply(self, lines: Sequence[str]) -> None:
        self.replay(lines)
        self._pending.extend(lines)

    def replay(self, lines: Iterable[str]) -> int:
        count = 0
        for line in lines:
            if not line.strip():
                continue
            normalization, key, entry = decode(line)
            if entry is None:
                self._entries.pop((normalization, key), None)
            else:
                self._entries[(normalization, key)] = entry
            count += 1
        return count

    def __len__(self) -> int:
        return len(self._entries)
