from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol, runtime_checkable

from einvoice.types import (
    ClassificationResult,
    Item,
    WriteReceipt,
)


@runtime_checkable
class DataSource(Protocol):
    """Produces items into the system from wherever a deployment's data lives."""

    def fetch(self) -> Iterator[Item]:
        """Yield items to be classified.

        Must yield every source record **exactly once** across the lifetime of a
        source's progress tracking, whether that is an ordered watermark or a
        claim flag the source owns on its own rows.

        Must be safe to call concurrently: two callers must never receive the same
        record.

        Must not treat a missing optional field as an error. An absent or
        unparseable line value is normal; the routing layer falls back to the
        strictest thresholds.
        """
        ...


@runtime_checkable
class OutputSink(Protocol):
    """Accepts finished classifications and writes them somewhere downstream."""

    def write(self, results: Iterable[ClassificationResult]) -> WriteReceipt:
        """Write results, returning what was accepted.

        Must be idempotent on retry: re-delivering results that were already
        written must not leave two downstream records for one result. That
        obligation covers repeating a delivery, not accumulating successive
        ones. Whether a caller may split one run across several calls is a
        separate question, answered by `supports_partial_results`.

        Must preserve the acceptance context on every record - which threshold
        band and policy version accepted it - since a category accepted under a
        lenient band is not equivalent evidence to one accepted under a strict
        band.

        A write call is all-or-nothing: either every result in the call becomes
        visible downstream or none does. This is stronger than the per-result
        atomicity the design asks for, and is what both built sinks can honestly
        provide - a single transaction for a store, a rename into place for a
        file. A consumer that reads during a write must never see a partial set,
        because a partial set is indistinguishable from a complete one.
        """
        ...

    def supports_partial_results(self) -> bool:
        """Whether a caller may deliver one run's results across several calls.

        True obliges the implementation to reconcile every result against what
        it already holds, keyed on the result's own identity, `(invoice_id,
        line_no)`: a later call must add to what earlier calls wrote rather than
        replace it, and a re-delivered result must update its own record in
        place. An upsert on a unique constraint over that key satisfies both
        obligations at once, which is how a store-backed sink answers True.

        False means each call replaces everything the sink wrote before, so the
        caller must pass the complete set every time. A caller that writes in
        batches keeps only the last batch, and a caller that cannot hold a whole
        run in memory needs a sink that answers True. Such a sink still meets
        `write`'s idempotency requirement, since rewriting the same complete set
        leaves the same downstream records.

        The answer is a property of the sink, not of a call: a caller may read
        it once and rely on it for the run.
        """
        ...
