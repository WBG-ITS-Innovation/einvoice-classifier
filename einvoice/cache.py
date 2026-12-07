from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from einvoice.ports import CacheFilter


@dataclass(frozen=True)
class CachedResult:
    category: str
    confidence: float
    source_tier: str
    context_fingerprint: str | None = None
    context_keys: tuple[str, ...] = ()
    model_versions: dict[str, str] = field(default_factory=dict)
    taxonomy_version: str | None = None
    cached_at: datetime | None = None


class _SingleEntryCache(Protocol):
    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None: ...

    def put(
        self, normalized_description: str, result: CachedResult, *, normalization: str
    ) -> None: ...


def lookup_each(
    cache: _SingleEntryCache, normalized_descriptions: Sequence[str], *, normalization: str
) -> dict[str, CachedResult]:
    found: dict[str, CachedResult] = {}
    for description in dict.fromkeys(normalized_descriptions):
        entry = cache.lookup(description, normalization=normalization)
        if entry is not None:
            found[description] = entry
    return found


def put_each(
    cache: _SingleEntryCache, entries: Sequence[tuple[str, CachedResult]], *, normalization: str
) -> None:
    for description, result in entries:
        cache.put(description, result, normalization=normalization)


class InMemoryCache:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], CachedResult] = {}

    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None:
        return self._entries.get((normalization, normalized_description))

    def put(self, normalized_description: str, result: CachedResult, *, normalization: str) -> None:
        self._entries[(normalization, normalized_description)] = result

    def lookup_many(
        self, normalized_descriptions: Sequence[str], *, normalization: str
    ) -> dict[str, CachedResult]:
        return lookup_each(self, normalized_descriptions, normalization=normalization)

    def put_many(self, entries: Sequence[tuple[str, CachedResult]], *, normalization: str) -> None:
        put_each(self, entries, normalization=normalization)

    def invalidate(self, filter: CacheFilter | None = None) -> int:
        if filter is None:
            removed = len(self._entries)
            self._entries.clear()
            return removed

        doomed = [key for key, entry in self._entries.items() if filter.matches(key[1], entry)]
        for key in doomed:
            del self._entries[key]
        return len(doomed)

    def __len__(self) -> int:
        return len(self._entries)
