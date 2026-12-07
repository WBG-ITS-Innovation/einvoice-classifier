from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.ports import (
    InvalidPolicy,
    InvalidTaxonomy,
    StoreCapabilities,
    UnknownVersion,
    VersionExists,
)

if TYPE_CHECKING:
    from taxonomy.schema import Taxonomy
    from thresholds.schema import ThresholdPolicy


class InMemoryReferenceStore:
    def __init__(
        self,
        validate_policy: Callable[[ThresholdPolicy], list[str]] | None = None,
        validate_taxonomy: Callable[[Taxonomy], list[str]] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        from taxonomy.schema import validate_taxonomy as default_validate_taxonomy
        from thresholds.schema import validate_policy as default_validate

        self._validate_policy = validate_policy or default_validate
        self._validate_taxonomy = validate_taxonomy or default_validate_taxonomy
        self._taxonomies: dict[str, Taxonomy] = {}
        self._policies: dict[str, ThresholdPolicy] = {}
        self._current_taxonomy: str | None = None
        self._current_policy: str | None = None
        self._changes: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def load_taxonomy(self, taxonomy: Taxonomy, *, actor: str | None = None) -> None:
        errors = self._validate_taxonomy(taxonomy)
        if errors:
            raise InvalidTaxonomy(taxonomy.version, errors)
        with self._lock:
            if taxonomy.version in self._taxonomies:
                raise VersionExists(
                    f"taxonomy version {taxonomy.version!r} already loaded; "
                    "past predictions reference it, so its contents must not change"
                )
            self._taxonomies[taxonomy.version] = taxonomy
            self._record("taxonomy", taxonomy.version, "load", actor)

    def load_threshold_policy(self, policy: ThresholdPolicy, *, actor: str | None = None) -> None:
        errors = self._validate_policy(policy)
        if errors:
            raise InvalidPolicy(policy.version, errors)
        with self._lock:
            if policy.version in self._policies:
                raise VersionExists(
                    f"policy version {policy.version!r} already loaded; "
                    "past predictions reference it, so its contents must not change"
                )
            self._policies[policy.version] = policy
            self._record("threshold_policy", policy.version, "load", actor)

    def current_taxonomy(self) -> Taxonomy | None:
        with self._lock:
            return self._taxonomies.get(self._current_taxonomy) if self._current_taxonomy else None

    def current_threshold_policy(self) -> ThresholdPolicy | None:
        with self._lock:
            return self._policies.get(self._current_policy) if self._current_policy else None

    def promote_taxonomy(self, version: str, *, actor: str | None = None) -> None:
        with self._lock:
            if version not in self._taxonomies:
                raise UnknownVersion(f"unknown taxonomy version {version!r}")
            self._current_taxonomy = version
            self._record("taxonomy", version, "promote", actor)

    def promote_threshold_policy(self, version: str, *, actor: str | None = None) -> None:
        with self._lock:
            if version not in self._policies:
                raise UnknownVersion(f"unknown policy version {version!r}")
            self._current_policy = version
            self._record("threshold_policy", version, "promote", actor)

    def changes(self) -> Iterator[Mapping[str, Any]]:
        with self._lock:
            return iter(list(self._changes))

    def _record(self, kind: str, version: str, action: str, actor: str | None) -> None:
        self._changes.append(
            {
                "kind": kind,
                "version": version,
                "action": action,
                "actor": actor,
                "occurred_at": self._now(),
                "notes": None,
            }
        )
