from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from einvoice.cache import CachedResult


@dataclass(frozen=True)
class CacheFilter:
    """Which cache entries an invalidation targets.

    Declarative rather than a callable so every adapter can honour it - a SQL
    store turns this into a WHERE clause, and an invalidation can be written into
    the audit record, which a lambda cannot be.

    Conditions combine conjunctively. An empty filter matches everything.
    """

    taxonomy_version: str | None = None
    source_tier: str | None = None
    cached_before: datetime | None = None
    keys: tuple[str, ...] | None = None

    def matches(self, key: str, entry: CachedResult) -> bool:
        """Whether one entry is targeted. For adapters that filter in-process."""
        if self.taxonomy_version is not None and entry.taxonomy_version != self.taxonomy_version:
            return False
        if self.source_tier is not None and entry.source_tier != self.source_tier:
            return False
        # An entry with no timestamp cannot be shown to predate the cutoff,
        # so it is left alone rather than assumed old.
        if self.cached_before is not None and (
            entry.cached_at is None or entry.cached_at >= self.cached_before
        ):
            return False
        return not (self.keys is not None and key not in self.keys)

    def summary(self) -> str:
        """What this targeted, for the invalidation audit record."""
        parts = []
        if self.taxonomy_version is not None:
            parts.append(f"taxonomy_version={self.taxonomy_version}")
        if self.source_tier is not None:
            parts.append(f"source_tier={self.source_tier}")
        if self.cached_before is not None:
            parts.append(f"cached_before={self.cached_before.isoformat()}")
        if self.keys is not None:
            parts.append(f"keys={len(self.keys)} explicit")
        return ", ".join(parts) if parts else "all entries"


@runtime_checkable
class Cache(Protocol):
    """Lookup table from a normalization and a normalized description to a previously computed answer.

    Stores and returns entries without interpreting them. Whether an entry is
    usable for a given item is the caller's decision.

    The key is the pair `(normalization, normalized_description)`, where
    `normalization` is the behaviour fingerprint of the configuration that
    produced the description. An entry is visible only under the normalization
    that wrote it, so a change of normalization starts a fresh set of entries
    rather than serving answers computed for different text.
    """

    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None:
        """Return the entry for this key under this normalization, or None if absent.

        Must never return an entry written under a different normalization, even
        when the description is identical.

        Must return whatever is stored **without judging it**: filtering on
        confidence or context here defeats the caller's admission logic, which is
        the only place those decisions belong.

        Must not mutate the stored entry, and must not treat absence as an error.
        A backend that tracks its own bookkeeping on a hit - a hit count, a last-hit
        timestamp - may update that alongside the read: those fields live outside
        `CachedResult`, so the entry this returns is unchanged either way.
        """
        ...

    def put(self, normalized_description: str, result: CachedResult, *, normalization: str) -> None:
        """Store an entry, overwriting any existing one for the same description under the same normalization.

        Must leave an entry for the same description under another normalization untouched.

        May assume the caller never writes a declined or failed classification.

        Overwrite unconditionally. In the cascade's default mode the caller writes
        only after a lookup missed or an existing entry was refused, so the
        incoming result cleared a bar at least as strict as the stored one. In
        write-only mode it writes without consulting the store at all, so a weaker
        answer can replace a stronger one.

        Must not attempt its own merge or "keep the better one" logic: it lacks
        the thresholds needed to know which is better, and a conditional upsert
        would silently turn write-only mode into a no-op.
        """
        ...

    def lookup_many(
        self, normalized_descriptions: Sequence[str], *, normalization: str
    ) -> dict[str, CachedResult]:
        """`lookup` for several descriptions at once, keyed by description.

        A description with no entry under this normalization is absent from the
        answer; a description given twice is looked up once. Every rule of
        `lookup` holds for each description: no entry from another
        normalization, no judging, no mutation of the entry.

        The answer must be what calling `lookup` on each description would
        return at one moment, so a caller that issues no `put` in between may
        use it in place of those calls.

        Must raise `StoreUnavailable` when the store cannot be reached, as must
        `put_many`, so the cascade stops instead of retrying each description.
        """
        ...

    def put_many(self, entries: Sequence[tuple[str, CachedResult]], *, normalization: str) -> None:
        """`put` for several `(normalized_description, result)` pairs at once.

        Must leave the store as calling `put` on each pair in order would: every
        rule of `put` holds for each pair, and when a description appears twice
        the later pair wins. An empty sequence is a no-op.
        """
        ...

    def invalidate(self, filter: CacheFilter | None = None) -> int:
        """Remove entries and return how many were removed.

        With `filter=None`, must remove everything, under every normalization - a
        taxonomy promotion requires it, and a partial invalidation there is
        incoherent.

        Every filter field applies across normalizations; `keys` names normalized
        descriptions and removes each under every normalization.

        Must honour every field set on `filter`: an adapter that ignores one
        removes more than was asked, silently, since the caller only sees a count.

        Must be safe to call concurrently with lookups; a lookup racing an
        invalidation may return either the old entry or None, but must not error.
        """
        ...
