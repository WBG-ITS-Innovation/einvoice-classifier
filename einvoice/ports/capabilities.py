from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# State layer
#
# The reference implementation is Postgres, but the pipeline depends on
# *semantics*, not on SQL. Methods below are named for the guarantee they need -
# `claim_pending`, not `select_for_update_skip_locked` - so an adapter is free to
# reach that guarantee however its store allows.
#
# Not every store can provide every guarantee. `StoreCapabilities` makes each
# adapter declare what it supports, with the degradation path written down.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreCapabilities:
    """What a state adapter can actually guarantee.

    Declarations must match behaviour: the conformance suite asserts that a
    declared capability passes its contract and that an undeclared one exhibits
    the documented degraded behaviour.
    """

    #: Can the store commit changes to several entities as one unit?
    #:
    #: Exactly-once ingest needs it: marking a landing record consumed and
    #: inserting the resulting item must succeed or fail together.
    #:
    #: **Degradation when absent:** ingest runs at-least-once. `(invoice_id,
    #: line_no)` is a natural key and re-inserting the same item is a no-op, so a
    #: duplicate delivery collapses instead of double-counting. An adapter without
    #: this must still satisfy the idempotency contract.
    atomic_multi_entity_write: bool

    #: Can `claim_pending` honour an ordering while still claiming atomically?
    #:
    #: Value-ordered tier-3 claiming needs it, so a run that hits its time budget
    #: leaves the least consequential work undone.
    #:
    #: **Degradation when absent:** claims come back unordered, and a truncated
    #: run defers an arbitrary slice rather than the cheapest one.
    ordered_claim: bool

    #: Can the store answer aggregate queries over historical predictions?
    #:
    #: Retrospective threshold simulation needs it - replaying a candidate policy
    #: against past predictions to see how escalation would have changed.
    #:
    #: **Degradation when absent:** simulation runs against an export instead of
    #: the live store.
    #:
    #: A `MetricsStore` reads the same flag as latency rather than capability: it
    #: answers correctly either way, by query or by walking its records, so a
    #: False flag there costs a caller time and never a different number.
    analytical_queries: bool
