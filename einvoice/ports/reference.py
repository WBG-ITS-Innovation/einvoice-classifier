from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from einvoice.ports.capabilities import StoreCapabilities

if TYPE_CHECKING:
    from taxonomy.schema import Taxonomy
    from thresholds.schema import ThresholdPolicy


@runtime_checkable
class ReferenceStore(Protocol):
    """Versioned reference data: the taxonomy and the threshold policy.

    One port for both, because their lifecycle is identical - load a version,
    promote one to current, exactly one current at a time, every change audited.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def load_taxonomy(self, taxonomy: Taxonomy, *, actor: str | None = None) -> None:
        """Store a taxonomy version without promoting it.

        Raises `VersionExists` rather than overwriting: past predictions reference
        the version, so silently changing its contents would falsify their audit
        trail.

        Raises `InvalidTaxonomy` for a taxonomy that fails structural validation -
        duplicate ids, empty descriptions, unresolved or self-referential parents,
        or a parent cycle. Validating here rather than at read time is what keeps
        every adapter agreeing on the same malformed input instead of each
        surfacing its own backend's failure mode.

        A refused load must leave no trace: no stored version, no audit entry.
        """
        ...

    def load_threshold_policy(self, policy: ThresholdPolicy, *, actor: str | None = None) -> None:
        """Store a policy version without promoting it.

        Raises `VersionExists` on a repeat load, and `InvalidPolicy` for bands that
        leave a gap, overlap, or fail to cover all values. Validating here rather
        than at read time is what lets the resolver be a plain lookup with no
        defensive fallback.

        A refused load must leave no trace: no stored version, no audit entry.
        """
        ...

    def current_taxonomy(self) -> Taxonomy | None:
        """The taxonomy version marked current, or None if none is."""
        ...

    def current_threshold_policy(self) -> ThresholdPolicy | None:
        """The policy version marked current, or None if none is."""
        ...

    def promote_taxonomy(self, version: str, *, actor: str | None = None) -> None:
        """Make a taxonomy version current, atomically.

        **Exactly one version may be current.** The switch must be atomic: a
        reader observing zero current versions or two would make concurrent
        classifications disagree about the label space.

        Must record the change for audit, and must raise `UnknownVersion` for a
        version that was never loaded - leaving the current version untouched.
        """
        ...

    def promote_threshold_policy(self, version: str, *, actor: str | None = None) -> None:
        """Make a policy version current, atomically. Same guarantees as taxonomy.

        Must not invalidate the cache: a new policy does not make a cached answer
        wrong, only possibly insufficient, and that is recomputed per lookup.
        """
        ...

    def changes(self) -> Iterator[Mapping[str, Any]]:
        """The audit trail of loads and promotions, oldest first.

        Must record who acted, so a change of acceptance policy is attributable.
        """
        ...
