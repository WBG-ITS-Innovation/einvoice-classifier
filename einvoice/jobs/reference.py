from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from einvoice.jobs._audit import _record_quietly
from einvoice.ports import CacheFilter

if TYPE_CHECKING:
    from einvoice.ports import AuditLog, Cache, LockService, ReferenceStore

TAXONOMY_LOCK = "taxonomy"
THRESHOLD_POLICY_LOCK = "threshold-policy"
SCHEMA_LOCK = "schema-migration"


@dataclass(frozen=True)
class PromoteReport:
    version: str
    cache_entries_removed: int


def promote_taxonomy_once(
    store: ReferenceStore,
    locks: LockService,
    cache: Cache,
    audit: AuditLog,
    *,
    version: str,
    actor: str | None,
    invalidate_cache: bool = True,
    lock_timeout: float | None = None,
) -> PromoteReport:
    with locks.acquire_exclusive(TAXONOMY_LOCK, timeout=lock_timeout):
        removed = 0
        if invalidate_cache:
            everything = CacheFilter()
            removed = cache.invalidate(everything)
            audit.record(
                "cache_invalidation",
                {
                    "actor": actor,
                    "reason": f"taxonomy promoted to {version}",
                    "rows_removed": removed,
                    "filter_summary": everything.summary(),
                },
            )
        store.promote_taxonomy(version, actor=actor)
    return PromoteReport(version=version, cache_entries_removed=removed)


@dataclass(frozen=True)
class InvalidationReport:
    removed: int
    filter_summary: str


def invalidate_cache_once(
    cache: Cache,
    locks: LockService,
    audit: AuditLog,
    *,
    filter: CacheFilter,
    actor: str | None,
    reason: str,
    lock_timeout: float | None = None,
) -> InvalidationReport:
    with locks.acquire_exclusive(TAXONOMY_LOCK, timeout=lock_timeout):
        removed = cache.invalidate(filter)
        summary = filter.summary()
        _record_quietly(
            audit,
            "cache_invalidation",
            {
                "actor": actor,
                "reason": reason,
                "rows_removed": removed,
                "filter_summary": summary,
            },
        )
    return InvalidationReport(removed=removed, filter_summary=summary)


def promote_threshold_policy_once(
    store: ReferenceStore,
    locks: LockService,
    *,
    version: str,
    actor: str | None,
    lock_timeout: float | None = None,
) -> None:
    with locks.acquire_exclusive(THRESHOLD_POLICY_LOCK, timeout=lock_timeout):
        store.promote_threshold_policy(version, actor=actor)
