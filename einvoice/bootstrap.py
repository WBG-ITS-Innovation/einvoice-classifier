from __future__ import annotations

import contextlib
from dataclasses import dataclass

from einvoice.ports import VersionExists


@dataclass(frozen=True)
class ReferenceBootstrap:
    taxonomy_version: str | None
    policy_version: str | None


def ensure_reference_data(store, *, taxonomy, policy, actor: str) -> ReferenceBootstrap:
    promoted_taxonomy = None
    if store.current_taxonomy() is None:
        with contextlib.suppress(VersionExists):
            store.load_taxonomy(taxonomy, actor=actor)
        store.promote_taxonomy(taxonomy.version, actor=actor)
        promoted_taxonomy = taxonomy.version

    promoted_policy = None
    if store.current_threshold_policy() is None:
        with contextlib.suppress(VersionExists):
            store.load_threshold_policy(policy, actor=actor)
        store.promote_threshold_policy(policy.version, actor=actor)
        promoted_policy = policy.version

    return ReferenceBootstrap(promoted_taxonomy, promoted_policy)
